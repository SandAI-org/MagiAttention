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

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>

namespace magi_attn_comm::grpcoll_symm {

template <typename T, typename U = T>
__host__ __device__ __forceinline__ constexpr auto ceil_div(T a, U b) {
  using R = std::common_type_t<T, U>;
  return (static_cast<R>(a) + static_cast<R>(b) - static_cast<R>(1)) / static_cast<R>(b);
}

template <typename T, typename U = T>
__host__ __device__ __forceinline__ constexpr auto constexpr_ceil_div(T a, U b) {
  return ceil_div<T, U>(a, b);
}

template <typename T, typename U = T>
__host__ __device__ __forceinline__ constexpr auto align_up(T a, U b) {
  using R = std::common_type_t<T, U>;
  return ceil_div<R, R>(static_cast<R>(a), static_cast<R>(b)) * static_cast<R>(b);
}

template <typename T, typename U = T>
__host__ __device__ __forceinline__ constexpr auto constexpr_align_up(T a, U b) {
  return align_up<T, U>(a, b);
}

template <typename T = void>
__host__ __device__ __forceinline__ T* advance_ptr(void* ptr, ptrdiff_t num_bytes) {
  return reinterpret_cast<T*>(static_cast<uint8_t*>(ptr) + num_bytes);
}

template <typename T = const void>
__host__ __device__ __forceinline__ const std::remove_const_t<T>* advance_ptr(const void* ptr, ptrdiff_t num_bytes) {
  return reinterpret_cast<const std::remove_const_t<T>*>(static_cast<const uint8_t*>(ptr) + num_bytes);
}

__host__ __device__ __forceinline__ ptrdiff_t ptr_diff(const void* ptr, const void* base) {
  return static_cast<const uint8_t*>(ptr) - static_cast<const uint8_t*>(base);
}

// Returns size_t (64-bit) so multiplying a uint32_t unit offset by unit_bytes()
// promotes to 64-bit without overflowing at 4 GiB (supports up to 64 GiB data / 16 GiB LSE).
__host__ __device__ __forceinline__ constexpr size_t unit_bytes(uint8_t group_idx) {
  return group_idx == kLseGroupIdx ? kLseUnitBytes : kDataUnitBytes;
}

} // namespace magi_attn_comm::grpcoll_symm
