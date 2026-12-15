/**********************************************************************************
 * Copyright (c) 2025-2026 SandAI. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *********************************************************************************/

#include "cuda_jit.hpp"

#include <Python.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <random>
#include <regex>
#include <sstream>
#include <string_view>
#include <system_error>
#include <unordered_set>

#include "../driver/cuda_driver.hpp"

namespace magi_attn_comm::grpcoll_symm {

namespace {

constexpr std::string_view kCommitFileName = ".committed";
constexpr std::string_view kCacheSchemaVersion = "symm_jit_v1";

// Release the Python GIL only when the interpreter is initialized and the calling
// thread actually holds it, so C++ threads and destructors stay safe.
class ScopedGilRelease {
 public:
  ScopedGilRelease() {
    if (Py_IsInitialized() != 0 && PyGILState_Check() != 0) {
      saved_ = PyEval_SaveThread();
    }
  }
  ~ScopedGilRelease() {
    if (saved_ != nullptr) {
      PyEval_RestoreThread(saved_);
    }
  }
  ScopedGilRelease(const ScopedGilRelease&) = delete;
  ScopedGilRelease& operator=(const ScopedGilRelease&) = delete;

 private:
  PyThreadState* saved_ = nullptr;
};

std::string get_env_str(const char* name) {
  const char* val = std::getenv(name);
  return val != nullptr ? std::string(val) : std::string{};
}

bool get_env_bool(const char* name) {
  const char* val = std::getenv(name);
  if (val == nullptr || val[0] == '\0') {
    return false;
  }
  const std::string_view sv(val);
  return sv == "1" || sv == "true" || sv == "TRUE" || sv == "yes" || sv == "YES" || sv == "on" || sv == "ON";
}

// 128-bit FNV-1a hasher (32 lowercase hex chars).
class Hash128 {
 public:
  void update(std::string_view data) noexcept {
    for (const unsigned char byte : data) {
      state_ ^= static_cast<unsigned __int128>(byte);
      state_ *= kFnvPrime;
    }
  }

  void update_field(std::string_view data) noexcept {
    const uint64_t len = static_cast<uint64_t>(data.size());
    update(std::string_view(reinterpret_cast<const char*>(&len), sizeof(len)));
    update(data);
  }

  std::string hex() const {
    const uint64_t hi = static_cast<uint64_t>(state_ >> 64);
    const uint64_t lo = static_cast<uint64_t>(state_);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << hi << std::setw(16) << lo;
    return oss.str();
  }

 private:
  static constexpr unsigned __int128 kFnvOffsetBasis =
      (static_cast<unsigned __int128>(0x6c62272e07bb0142ULL) << 64) | static_cast<unsigned __int128>(0x62b821756295c58dULL);
  static constexpr unsigned __int128 kFnvPrime = (static_cast<unsigned __int128>(0x0000000001000000ULL) << 64) | static_cast<unsigned __int128>(0x000000000000013bULL);
  unsigned __int128 state_ = kFnvOffsetBasis;
};

std::string shell_quote(std::string_view raw) {
  std::string out;
  out.reserve(raw.size() + 2);
  out.push_back('\'');
  for (const char c : raw) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out.push_back(c);
    }
  }
  out.push_back('\'');
  return out;
}

std::string join_quoted_command(const std::vector<std::string>& args) {
  std::string cmd;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i > 0) {
      cmd.push_back(' ');
    }
    cmd += shell_quote(args[i]);
  }
  return cmd;
}

std::string run_shell_command(const std::string& command, bool print_command = false) {
  SYMM_HOST_ASSERT(!command.empty(), "JIT external command must not be empty");
  if (print_command) {
    std::fprintf(stdout, "[grpcoll_symm jit] Running: %s\n", command.c_str());
    std::fflush(stdout);
  }

  const std::string full_cmd = command + " 2>&1";
  const auto closer = [](FILE* fp) {
    if (fp != nullptr) {
      ::pclose(fp);
    }
  };
  std::unique_ptr<FILE, decltype(closer)> pipe(::popen(full_cmd.c_str(), "r"), closer);
  SYMM_HOST_ASSERT(pipe != nullptr, "Failed to launch external command: " + command);

  std::array<char, 1024> buf{};
  std::string output;
  while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe.get()) != nullptr) {
    output += buf.data();
  }

  const int status = ::pclose(pipe.release());
  const int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : -1);
  SYMM_HOST_ASSERT(exit_code == 0, "External command failed (exit_code=" + std::to_string(exit_code) + "):\n" + command + (output.empty() ? "" : ("\n" + output)));
  return output;
}

bool is_executable(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(path, ec) && !ec && (::access(path.c_str(), X_OK) == 0);
}

void fsync_path(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    const std::error_code ec(errno, std::generic_category());
    SYMM_HOST_ASSERT(false, "Failed to open for fsync: " + path.string() + ": " + ec.message());
  }
  const int rc = ::fsync(fd);
  const int saved_errno = errno;
  ::close(fd);
  if (rc != 0) {
    const std::error_code ec(saved_errno, std::generic_category());
    SYMM_HOST_ASSERT(false, "Failed to fsync: " + path.string() + ": " + ec.message());
  }
}

void set_shared_perms(const std::filesystem::path& path, bool is_dir, bool shared) {
  if (!shared) {
    return;
  }
  std::error_code ec;
  const auto st = std::filesystem::status(path, ec);
  if (ec) {
    return;
  }
  const auto sgid = is_dir ? (st.permissions() & std::filesystem::perms::set_gid) : std::filesystem::perms::none;
  const auto mode = static_cast<std::filesystem::perms>(is_dir ? 0775 : 0664) | sgid;
  std::filesystem::permissions(path, mode, std::filesystem::perm_options::replace, ec);
}

void make_dirs(const std::filesystem::path& path, bool shared = false) {
  std::error_code ec;
  const bool created = std::filesystem::create_directories(path, ec);
  SYMM_HOST_ASSERT(created || !ec, "Failed to create directory " + path.string() + ": " + ec.message());
  if (created) {
    set_shared_perms(path, true, shared);
  }
}

void write_file_sync(const std::filesystem::path& path, std::string_view data, bool shared = false) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  SYMM_HOST_ASSERT(out.is_open(), "Failed to open file for writing: " + path.string());
  if (!data.empty()) {
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    SYMM_HOST_ASSERT(static_cast<bool>(out), "Failed to write file: " + path.string());
  }
  out.close();
  SYMM_HOST_ASSERT(static_cast<bool>(out), "Failed to close file after writing: " + path.string());
  set_shared_perms(path, false, shared);
  fsync_path(path);
}

void fsync_dir_recursive(const std::filesystem::path& dir_path, bool shared) {
  set_shared_perms(dir_path, true, shared);
  for (const auto& entry : std::filesystem::directory_iterator(dir_path)) {
    const auto st = entry.symlink_status();
    if (std::filesystem::is_directory(st)) {
      fsync_dir_recursive(entry.path(), shared);
    } else if (std::filesystem::is_regular_file(st)) {
      set_shared_perms(entry.path(), false, shared);
      fsync_path(entry.path());
    }
  }
  fsync_path(dir_path);
}

// Distributed-filesystem-safe recursive removal (avoids std::filesystem::remove_all
// crashes when concurrent processes modify sibling entries).
void safe_remove_all(const std::filesystem::path& path) noexcept {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec) || ec) {
    return;
  }
  if (!std::filesystem::is_directory(path, ec) || ec) {
    std::filesystem::remove(path, ec);
    return;
  }
  auto it = std::filesystem::directory_iterator(path, std::filesystem::directory_options::skip_permission_denied, ec);
  const std::filesystem::directory_iterator end;
  while (it != end && !ec) {
    const auto child = it->path();
    it.increment(ec);
    safe_remove_all(child);
  }
  std::filesystem::remove(path, ec);
}

void try_update_mtime(const std::filesystem::path& path) noexcept {
  std::error_code ec;
  std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

std::string make_unique_tmp_name() {
  static std::atomic<uint64_t> seq{0};
  thread_local std::mt19937_64 rng([]() {
    std::random_device rd;
    return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  }());
  std::ostringstream oss;
  oss << "p" << ::getpid() << "_" << seq.fetch_add(1, std::memory_order_relaxed) << "_" << std::hex << rng();
  return oss.str();
}

std::vector<std::filesystem::path> parse_colon_paths(const std::string& raw) {
  std::vector<std::filesystem::path> out;
  size_t begin = 0;
  while (true) {
    const size_t end = raw.find(':', begin);
    const std::string item = raw.substr(begin, end == std::string::npos ? std::string::npos : (end - begin));
    SYMM_HOST_ASSERT(!item.empty(), "JIT cache path list contains an empty entry: '" + raw + "'");
    out.emplace_back(std::filesystem::absolute(item).lexically_normal());
    if (end == std::string::npos) {
      break;
    }
    begin = end + 1;
  }
  return out;
}

// Auto-locate magi_attention/csrc/comm/grpcoll_symm/include relative to this shared library.
std::filesystem::path detect_default_include_dir() {
  Dl_info info{};
  if (::dladdr(reinterpret_cast<const void*>(&detect_default_include_dir), &info) != 0 && info.dli_fname != nullptr) {
    std::error_code ec;
    const auto so_path = std::filesystem::weakly_canonical(info.dli_fname, ec);
    if (!ec) {
      const auto candidate = so_path.parent_path() / "csrc" / "comm" / "grpcoll_symm" / "include";
      if (std::filesystem::is_directory(candidate, ec) && !ec) {
        return candidate;
      }
    }
  }
  SYMM_HOST_ASSERT(false, "Failed to locate grpcoll_symm JIT header directory automatically; set MAGI_ATTENTION_GRPCOLL_SYMM_JIT_INCLUDE_DIR or call configure_jit()");
}

// Recursively parse #include <grpcoll_symm/...> and #include "grpcoll_symm/..." directives
// and fold every transitive header's path + content into a 128-bit digest.
class HeaderContentHasher {
 public:
  explicit HeaderContentHasher(const std::filesystem::path& include_dir) : include_dir_(include_dir) {}

  void hash_source(std::string_view code, Hash128& out_hash) {
    out_hash.update_field(code);
    std::string_view view = code;
    while (!view.empty()) {
      const size_t nl = view.find('\n');
      const std::string_view line = (nl == std::string_view::npos) ? view : view.substr(0, nl);
      const std::string_view inc = parse_symm_include(line);
      if (!inc.empty()) {
        out_hash.update_field(inc);
        out_hash.update_field(hash_header(inc));
      }
      view.remove_prefix(nl == std::string_view::npos ? view.size() : (nl + 1));
    }
  }

 private:
  static std::string_view trim_left(std::string_view s) noexcept {
    const size_t pos = s.find_first_not_of(" \t\f\v\r");
    return pos == std::string_view::npos ? std::string_view{} : s.substr(pos);
  }

  static std::string_view parse_symm_include(std::string_view line) noexcept {
    line = trim_left(line);
    if (line.empty() || line.front() != '#') {
      return {};
    }
    line = trim_left(line.substr(1));
    constexpr std::string_view kInclude = "include";
    if (line.size() < kInclude.size() || line.substr(0, kInclude.size()) != kInclude) {
      return {};
    }
    line = trim_left(line.substr(kInclude.size()));
    if (line.empty()) {
      return {};
    }
    const char open = line.front();
    if (open != '<' && open != '"') {
      return {};
    }
    const char close = (open == '<') ? '>' : '"';
    const size_t end = line.find(close, 1);
    if (end == std::string_view::npos || end <= 1) {
      return {};
    }
    const std::string_view target = line.substr(1, end - 1);
    constexpr std::string_view kPrefix = "grpcoll_symm/";
    if (target.size() > kPrefix.size() && target.substr(0, kPrefix.size()) == kPrefix) {
      return target;
    }
    return {};
  }

  const std::string& hash_header(std::string_view rel_path) {
    const std::string key(rel_path);
    if (const auto it = memo_.find(key); it != memo_.end()) {
      return it->second;
    }
    SYMM_HOST_ASSERT(!visiting_.contains(key), "Circular header include detected while hashing: " + key);
    visiting_.insert(key);
    try {
      const auto full_path = include_dir_ / key;
      std::ifstream in(full_path, std::ios::binary);
      SYMM_HOST_ASSERT(in.is_open(), "Failed to open JIT header for hashing: " + full_path.string());
      const std::string content{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
      Hash128 h;
      hash_source(content, h);
      visiting_.erase(key);
      return memo_.emplace(key, h.hex()).first->second;
    } catch (...) {
      visiting_.erase(key);
      throw;
    }
  }

  std::filesystem::path include_dir_;
  std::unordered_map<std::string, std::string> memo_;
  std::unordered_set<std::string> visiting_;
};

// RAII wrapper for a temporary build directory; cleans up uncommitted artifacts on error.
class TempDirGuard {
 public:
  explicit TempDirGuard(std::filesystem::path path) : path_(std::move(path)) {}
  ~TempDirGuard() {
    if (armed_) {
      safe_remove_all(path_);
    }
  }
  TempDirGuard(const TempDirGuard&) = delete;
  TempDirGuard& operator=(const TempDirGuard&) = delete;

  void disarm() noexcept {
    armed_ = false;
  }

  const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  std::filesystem::path path_;
  bool armed_ = true;
};

struct JitCompileOptions {
  bool compile_disabled = false;
  bool force_build = false;
  bool no_build_cache = false;
  bool verbose = false;
  bool debug = false;
  bool ptxas_verbose = false;
  bool dump_ptx = false;
  bool dump_sass = false;
  bool check_no_spills = false;
  bool check_no_local_memory = false;
};

JitCompileOptions read_compile_options() {
  JitCompileOptions opts{};
  opts.compile_disabled = get_env_bool("MAGI_ATTENTION_JIT_COMPILE_DISABLED");
  opts.force_build = get_env_bool("MAGI_ATTENTION_FORCE_JIT_BUILD");
  opts.no_build_cache = get_env_bool("MAGI_ATTENTION_NO_BUILD_CACHE");
  opts.debug = get_env_bool("MAGI_ATTENTION_BUILD_DEBUG");
  opts.verbose = opts.debug || get_env_bool("MAGI_ATTENTION_BUILD_VERBOSE") || get_env_bool("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_VERBOSE");
  opts.ptxas_verbose = opts.debug || get_env_bool("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_PTXAS_VERBOSE");
  const bool dump_asm = opts.debug || get_env_bool("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_DUMP_ASM");
  opts.dump_ptx = dump_asm || get_env_bool("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_DUMP_PTX");
  opts.dump_sass = dump_asm || get_env_bool("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_DUMP_SASS");
  opts.check_no_spills = get_env_bool("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_CHECK_NO_SPILLS");
  opts.check_no_local_memory = get_env_bool("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_CHECK_NO_LOCAL_MEMORY");
  return opts;
}

std::string format_sm_arch(int cc_major, int cc_minor, int nvcc_major, int nvcc_minor) {
  SYMM_HOST_ASSERT(
      cc_major >= 9, "grpcoll_symm requires SM90+ (Hopper or newer) GPU; detected compute capability " + std::to_string(cc_major) + "." + std::to_string(cc_minor));
  if (cc_major == 9) {
    return std::to_string(cc_major * 10 + cc_minor) + "a";
  }
  if (nvcc_major > 12 || (nvcc_major == 12 && nvcc_minor >= 9)) {
    return std::to_string(cc_major * 10) + "f";
  }
  return std::to_string(cc_major * 10 + cc_minor) + "a";
}

std::shared_ptr<JitKernel> load_cubin_from_dir(const std::filesystem::path& dir, bool verbose) {
  const auto cubin_path = dir / "kernel.cubin";
  std::error_code ec;
  SYMM_HOST_ASSERT(std::filesystem::is_regular_file(cubin_path, ec) && !ec, "Missing compiled CUDA cubin: " + cubin_path.string());

  const auto start = std::chrono::steady_clock::now();
  const auto& api = CudaDriverApi::instance();

  CUlibrary lib = nullptr;
  CUDA_DRIVER_CHECK(api.cu_library_load_from_file(&lib, cubin_path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0));

  CUfunction fn = nullptr;
  try {
    unsigned int num_kernels = 0;
    CUDA_DRIVER_CHECK(api.cu_library_get_kernel_count(&num_kernels, lib));
    SYMM_HOST_ASSERT(num_kernels == 1, "Expected exactly 1 kernel in " + cubin_path.string() + ", found " + std::to_string(num_kernels));

    CUkernel cu_kernel = nullptr;
    CUDA_DRIVER_CHECK(api.cu_library_enumerate_kernels(&cu_kernel, 1, lib));
    CUDA_DRIVER_CHECK(api.cu_kernel_get_function(&fn, cu_kernel));
  } catch (...) {
    (void)api.cu_library_unload(lib);
    throw;
  }

  if (verbose) {
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    std::fprintf(stdout, "[grpcoll_symm jit] Loaded %s (%.2f ms)\n", cubin_path.c_str(), elapsed.count());
    std::fflush(stdout);
  }
  return std::make_shared<JitKernel>(lib, fn, dir.string());
}

} // namespace

JitKernel::JitKernel(CUlibrary library, CUfunction function, std::string cache_dir) noexcept
    : library_(library), function_(function), cache_dir_(std::move(cache_dir)) {}

JitKernel::~JitKernel() noexcept {
  if (library_ != nullptr) {
    // Ignore errors during static teardown when the CUDA driver may already be deinitialized.
    try {
      (void)CudaDriverApi::instance().cu_library_unload(library_);
    } catch (...) {
    }
    library_ = nullptr;
    function_ = nullptr;
  }
}

void JitKernel::launch_raw(cudaStream_t stream, uint32_t grid_x, uint32_t block_x, size_t dynamic_smem_bytes, void** kernel_params) const {
  SYMM_HOST_ASSERT(function_ != nullptr, "JitKernel must be loaded before launch");
  SYMM_HOST_ASSERT(grid_x > 0 && block_x > 0, "JitKernel launch requires positive grid_x and block_x");

  const auto& api = CudaDriverApi::instance();
  const int req_smem = static_cast<int>(dynamic_smem_bytes);
  if (req_smem > max_configured_smem_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(smem_mu_);
    if (req_smem > max_configured_smem_.load(std::memory_order_relaxed)) {
      CUDA_DRIVER_CHECK(api.cu_func_set_attribute(function_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, req_smem));
      max_configured_smem_.store(req_smem, std::memory_order_release);
    }
  }

  CUlaunchConfig cfg{};
  cfg.gridDimX = grid_x;
  cfg.gridDimY = 1;
  cfg.gridDimZ = 1;
  cfg.blockDimX = block_x;
  cfg.blockDimY = 1;
  cfg.blockDimZ = 1;
  cfg.sharedMemBytes = static_cast<unsigned int>(dynamic_smem_bytes);
  cfg.hStream = static_cast<CUstream>(stream);
  cfg.attrs = nullptr;
  cfg.numAttrs = 0;

  CUDA_DRIVER_CHECK(api.cu_launch_kernel_ex(&cfg, function_, kernel_params, nullptr));
}

JitRuntime::JitRuntime() {
  refresh_fast_flags_locked();
}

JitRuntime& JitRuntime::instance() {
  static JitRuntime runtime;
  return runtime;
}

void JitRuntime::refresh_fast_flags_locked() {
  bypass_mem_cache_ = get_env_bool("MAGI_ATTENTION_FORCE_JIT_BUILD") || get_env_bool("MAGI_ATTENTION_NO_BUILD_CACHE");
}

void JitRuntime::configure(std::optional<std::string> include_dir, std::optional<std::string> cache_dir) {
  std::unique_lock<std::shared_mutex> lock(cache_mu_);
  if (include_dir.has_value() && !include_dir->empty()) {
    include_dir_override_ = std::filesystem::absolute(*include_dir).lexically_normal();
  } else {
    include_dir_override_.reset();
  }
  if (cache_dir.has_value() && !cache_dir->empty()) {
    cache_dirs_override_ = parse_colon_paths(*cache_dir);
  } else {
    cache_dirs_override_.reset();
  }
  mem_cache_.clear();
  refresh_fast_flags_locked();
}

void JitRuntime::clear_cache() {
  std::unique_lock<std::shared_mutex> lock(cache_mu_);
  mem_cache_.clear();
  refresh_fast_flags_locked();
}

std::filesystem::path JitRuntime::resolve_include_dir() const {
  if (include_dir_override_.has_value()) {
    return *include_dir_override_;
  }
  const std::string env_dir = get_env_str("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_INCLUDE_DIR");
  if (!env_dir.empty()) {
    return std::filesystem::absolute(env_dir).lexically_normal();
  }
  return detect_default_include_dir();
}

std::vector<std::filesystem::path> JitRuntime::resolve_cache_dirs() const {
  if (cache_dirs_override_.has_value()) {
    return *cache_dirs_override_;
  }
  const std::string env_dirs = get_env_str("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_CACHE_DIR");
  if (!env_dirs.empty()) {
    return parse_colon_paths(env_dirs);
  }
  std::string base = get_env_str("MAGI_ATTENTION_WORKSPACE_BASE");
  if (base.empty()) {
    base = get_env_str("HOME");
  }
  SYMM_HOST_ASSERT(!base.empty(), "Neither MAGI_ATTENTION_WORKSPACE_BASE nor HOME is set for grpcoll_symm JIT cache");
  return {std::filesystem::absolute(std::filesystem::path(base) / ".cache" / "magi_attention" / "symm_jit").lexically_normal()};
}

std::string JitRuntime::primary_cache_dir() const {
  std::shared_lock<std::shared_mutex> lock(cache_mu_);
  return resolve_cache_dirs().front().string();
}

const JitRuntime::ToolkitInfo& JitRuntime::ensure_toolkit() const {
  std::lock_guard<std::mutex> lock(toolkit_mu_);
  if (toolkit_.has_value()) {
    return *toolkit_;
  }

  std::filesystem::path cuda_home;
  std::string home_env = get_env_str("CUDA_HOME");
  if (home_env.empty()) {
    home_env = get_env_str("CUDA_PATH");
  }
  if (!home_env.empty()) {
    cuda_home = std::filesystem::absolute(home_env).lexically_normal();
  }
  if (cuda_home.empty()) {
    try {
      std::string which_out = run_shell_command("which nvcc");
      while (!which_out.empty() && (which_out.back() == '\n' || which_out.back() == '\r')) {
        which_out.pop_back();
      }
      if (!which_out.empty()) {
        cuda_home = std::filesystem::absolute(which_out).lexically_normal().parent_path().parent_path();
      }
    } catch (...) {
    }
  }
  if (cuda_home.empty() && std::filesystem::exists("/usr/local/cuda")) {
    cuda_home = "/usr/local/cuda";
  }

  std::filesystem::path nvcc_path;
  const std::string nvcc_override = get_env_str("MAGI_ATTENTION_GRPCOLL_SYMM_JIT_NVCC");
  if (!nvcc_override.empty()) {
    nvcc_path = std::filesystem::absolute(nvcc_override).lexically_normal();
    if (cuda_home.empty()) {
      cuda_home = nvcc_path.parent_path().parent_path();
    }
  } else {
    SYMM_HOST_ASSERT(!cuda_home.empty() && std::filesystem::exists(cuda_home), "Failed to locate CUDA toolkit (set CUDA_HOME or MAGI_ATTENTION_GRPCOLL_SYMM_JIT_NVCC)");
    nvcc_path = cuda_home / "bin" / "nvcc";
  }
  SYMM_HOST_ASSERT(is_executable(nvcc_path), "nvcc is not executable: " + nvcc_path.string());

  const std::string ver_out = run_shell_command(shell_quote(nvcc_path.string()) + " --version");
  std::smatch m;
  SYMM_HOST_ASSERT(std::regex_search(ver_out, m, std::regex(R"(release (\d+)\.(\d+))")), "Failed to parse nvcc version from output:\n" + ver_out);
  const int nvcc_major = std::stoi(m[1].str());
  const int nvcc_minor = std::stoi(m[2].str());
  SYMM_HOST_ASSERT(nvcc_major >= 12, "grpcoll_symm JIT requires CUDA 12.0+, got nvcc " + std::to_string(nvcc_major) + "." + std::to_string(nvcc_minor));

  const auto cuobjdump_candidate = cuda_home / "bin" / "cuobjdump";
  std::optional<std::filesystem::path> cuobjdump = is_executable(cuobjdump_candidate) ? std::optional(cuobjdump_candidate) : std::nullopt;

  toolkit_.emplace(
      ToolkitInfo{
          std::move(cuda_home),
          std::move(nvcc_path),
          std::move(cuobjdump),
          ver_out,
          nvcc_major,
          nvcc_minor,
      });
  return *toolkit_;
}

std::shared_ptr<JitKernel> JitRuntime::get_or_compile(const std::string& cache_key, const std::string& tag, const std::string& source) {
  int dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&dev));
  SYMM_HOST_ASSERT(dev >= 0, "Invalid active CUDA device ordinal in JitRuntime::get_or_compile");

  const std::string full_key = std::to_string(dev) + ":" + cache_key;
  std::filesystem::path include_dir;
  std::vector<std::filesystem::path> cache_dirs;
  {
    std::shared_lock<std::shared_mutex> lock(cache_mu_);
    if (!bypass_mem_cache_) {
      if (const auto it = mem_cache_.find(full_key); it != mem_cache_.end()) {
        return it->second;
      }
    }
    include_dir = resolve_include_dir();
    cache_dirs = resolve_cache_dirs();
  }

  // Validate tag characters so cache directory names stay clean and portable.
  SYMM_HOST_ASSERT(
      !tag.empty() &&
          std::all_of(tag.begin(), tag.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }),
      "Invalid JIT cache tag: '" + tag + "'");

  ScopedGilRelease gil_release;

  // Ensure the primary CUDA context is initialized on this device before Driver API library calls.
  CUDA_RUNTIME_CHECK(cudaFree(nullptr));

  const JitCompileOptions opts = read_compile_options();
  const ToolkitInfo& toolkit = ensure_toolkit();
  const auto [cc_major, cc_minor] = get_cuda_compute_capability(dev);
  const std::string arch = format_sm_arch(cc_major, cc_minor, toolkit.nvcc_major, toolkit.nvcc_minor);

  // Build deterministic non-RDC, IEEE-754 compliant nvcc flags (never -use_fast_math, never -rdc=true).
  std::vector<std::string> compile_flags = {
      "--gpu-architecture=sm_" + arch,
      "-O3",
      "--compiler-options=-O3",
      "--compiler-options=-fPIC",
      "-std=c++20",
      "--expt-relaxed-constexpr",
      "--ptxas-options=--register-usage-level=10",
      "--generate-line-info",
  };
  if (!opts.debug) {
    compile_flags.emplace_back("-DNDEBUG");
  }
  if (opts.ptxas_verbose) {
    compile_flags.emplace_back("--ptxas-options=--verbose");
  }
  if (opts.check_no_spills) {
    compile_flags.emplace_back("--ptxas-options=--warn-on-spills");
  }
  if (opts.check_no_local_memory) {
    compile_flags.emplace_back("--ptxas-options=--warn-on-local-memory-usage");
  }

  // Compute content-addressed 128-bit digest (independent of absolute include_dir path).
  Hash128 hasher;
  hasher.update_field(kCacheSchemaVersion);
  hasher.update_field(toolkit.nvcc_version_str);
  for (const auto& flag : compile_flags) {
    hasher.update_field(flag);
  }
  hasher.update_field(opts.dump_ptx ? "dump_ptx=1" : "dump_ptx=0");
  hasher.update_field(opts.dump_sass ? "dump_sass=1" : "dump_sass=0");
  HeaderContentHasher header_hasher(include_dir);
  header_hasher.hash_source(source, hasher);
  const std::string digest = hasher.hex();
  const std::string entry_name = tag + "." + digest;

  // Lookup disk cache unless bypassed by FORCE_JIT_BUILD or NO_BUILD_CACHE.
  if (!opts.force_build && !opts.no_build_cache) {
    for (const auto& root : cache_dirs) {
      const auto candidate = root / "cache" / entry_name;
      std::error_code ec;
      if (std::filesystem::exists(candidate / kCommitFileName, ec) && !ec) {
        try_update_mtime(candidate / kCommitFileName);
        auto kernel = load_cubin_from_dir(candidate, opts.verbose);
        std::unique_lock<std::shared_mutex> lock(cache_mu_);
        return mem_cache_.emplace(full_key, std::move(kernel)).first->second;
      }
    }
  }

  // Disk cache miss (or forced rebuild): guard against MAGI_ATTENTION_JIT_COMPILE_DISABLED=1.
  SYMM_HOST_ASSERT(
      !opts.compile_disabled,
      "JIT compilation is disabled via MAGI_ATTENTION_JIT_COMPILE_DISABLED=1; missing cached cubin for '" + tag + "' (digest=" + digest +
          ", primary_cache_dir=" + cache_dirs.front().string() + ")");

  const auto& primary_root = cache_dirs.front();
  std::error_code perm_ec;
  const auto root_st = std::filesystem::status(primary_root, perm_ec);
  const bool shared_cache = !perm_ec && std::filesystem::exists(root_st) && ((root_st.permissions() & std::filesystem::perms::set_gid) != std::filesystem::perms::none);

  const auto tmp_dir = primary_root / "tmp" / make_unique_tmp_name();
  make_dirs(tmp_dir.parent_path(), shared_cache);
  make_dirs(tmp_dir, shared_cache);
  TempDirGuard tmp_guard(tmp_dir);

  const auto src_path = tmp_dir / "kernel.cu";
  const auto cubin_path = tmp_dir / "kernel.cubin";
  write_file_sync(src_path, source, shared_cache);

  std::vector<std::string> nvcc_args = {
      toolkit.nvcc.string(),
      src_path.string(),
      "--cubin",
      "--output-file",
      cubin_path.string(),
  };
  nvcc_args.insert(nvcc_args.end(), compile_flags.begin(), compile_flags.end());
  nvcc_args.emplace_back("--include-path");
  nvcc_args.emplace_back(include_dir.string());
  const auto cccl_dir = toolkit.cuda_home / "include" / "cccl";
  std::error_code cccl_ec;
  if (std::filesystem::is_directory(cccl_dir, cccl_ec) && !cccl_ec) {
    nvcc_args.emplace_back("--include-path");
    nvcc_args.emplace_back(cccl_dir.string());
  }

  const std::string cd_prefix = "cd " + shell_quote(tmp_dir.string()) + " && ";
  const std::string nvcc_cmd = join_quoted_command(nvcc_args);

  const auto compile_start = std::chrono::steady_clock::now();
  const std::string nvcc_output = run_shell_command(cd_prefix + nvcc_cmd, opts.verbose);
  if ((opts.ptxas_verbose || opts.verbose) && !nvcc_output.empty()) {
    std::fputs(nvcc_output.c_str(), stdout);
    std::fflush(stdout);
  }

  if (opts.check_no_spills) {
    SYMM_HOST_ASSERT(
        !std::regex_search(nvcc_output, std::regex(R"(spilled\s+to\s+local\s+memory)", std::regex::icase)),
        "PTXAS reported register spills for '" + tag + "':\n" + nvcc_output);
  }
  if (opts.check_no_local_memory) {
    SYMM_HOST_ASSERT(
        !std::regex_search(nvcc_output, std::regex(R"(local\s+memory\s+used)", std::regex::icase)),
        "PTXAS reported local memory usage for '" + tag + "':\n" + nvcc_output);
  }

  std::error_code cubin_ec;
  SYMM_HOST_ASSERT(
      std::filesystem::is_regular_file(cubin_path, cubin_ec) && !cubin_ec && std::filesystem::file_size(cubin_path, cubin_ec) > 0 && !cubin_ec,
      "nvcc did not produce a valid cubin: " + cubin_path.string());

  if (opts.dump_ptx) {
    const auto ptx_path = tmp_dir / "kernel.ptx";
    auto ptx_args = nvcc_args;
    ptx_args[2] = "--ptx";
    ptx_args[4] = ptx_path.string();
    (void)run_shell_command(cd_prefix + join_quoted_command(ptx_args), opts.verbose);
    std::error_code ptx_ec;
    SYMM_HOST_ASSERT(
        std::filesystem::is_regular_file(ptx_path, ptx_ec) && !ptx_ec && std::filesystem::file_size(ptx_path, ptx_ec) > 0 && !ptx_ec,
        "nvcc did not produce a valid PTX file: " + ptx_path.string());
  }

  if (opts.dump_sass) {
    SYMM_HOST_ASSERT(toolkit.cuobjdump.has_value(), "cuobjdump is required for SASS dump but was not found under " + toolkit.cuda_home.string());
    const auto sass_path = tmp_dir / "kernel.sass";
    const std::string sass_cmd = shell_quote(toolkit.cuobjdump->string()) + " --dump-sass " + shell_quote(cubin_path.string());
    const std::string sass = run_shell_command(cd_prefix + sass_cmd, opts.verbose);
    SYMM_HOST_ASSERT(!sass.empty(), "cuobjdump produced empty SASS for " + cubin_path.string());
    write_file_sync(sass_path, sass, shared_cache);
  }

  std::ostringstream meta;
  meta << "tag=" << tag << "\n"
       << "digest=" << digest << "\n"
       << "arch=sm_" << arch << "\n"
       << "command=" << nvcc_cmd << "\n";
  write_file_sync(tmp_dir / "meta.txt", meta.str(), shared_cache);

  if (opts.verbose) {
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - compile_start;
    std::fprintf(stdout, "[grpcoll_symm jit] Compiled %s (sm_%s, %.1f ms)\n", entry_name.c_str(), arch.c_str(), elapsed.count());
    std::fflush(stdout);
  }

  // NO_BUILD_CACHE mode: load directly from tmp_dir and let TempDirGuard remove it.
  if (opts.no_build_cache) {
    return load_cubin_from_dir(tmp_dir, opts.verbose);
  }

  // Publish atomically into <primary_root>/cache/<tag>.<digest>.
  write_file_sync(tmp_dir / kCommitFileName, "", shared_cache);
  fsync_dir_recursive(tmp_dir, shared_cache);

  const auto commit_dir = primary_root / "cache" / entry_name;
  make_dirs(commit_dir.parent_path(), shared_cache);

  if (opts.force_build) {
    std::error_code rm_ec;
    if (std::filesystem::exists(commit_dir, rm_ec) && !rm_ec) {
      const auto trash_dir = primary_root / "tmp" / ("stale_" + make_unique_tmp_name());
      std::filesystem::rename(commit_dir, trash_dir, rm_ec);
      if (!rm_ec) {
        safe_remove_all(trash_dir);
      }
    }
  }

  std::error_code rename_ec;
  std::filesystem::rename(tmp_dir, commit_dir, rename_ec);
  if (rename_ec) {
    // Another process published the exact same content-addressed entry concurrently.
    safe_remove_all(tmp_dir);
    tmp_guard.disarm();
    std::error_code check_ec;
    SYMM_HOST_ASSERT(
        std::filesystem::exists(commit_dir / kCommitFileName, check_ec) && !check_ec,
        "Failed to publish JIT cache entry " + commit_dir.string() + ": " + rename_ec.message());
  } else {
    tmp_guard.disarm();
  }

  auto kernel = load_cubin_from_dir(commit_dir, opts.verbose);
  if (!opts.force_build) {
    std::unique_lock<std::shared_mutex> lock(cache_mu_);
    return mem_cache_.emplace(full_key, std::move(kernel)).first->second;
  }
  return kernel;
}

} // namespace magi_attn_comm::grpcoll_symm
