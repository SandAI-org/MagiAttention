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

/* Equal-count hierarchical dispatch. All mutable state is per invocation.
 * Floating-point contraction and fast-math remain disabled.
 */
#define _POSIX_C_SOURCE 200809L
#ifndef OPT_PC
#define OPT_PC 1
#endif
#ifndef OPT_PS64
#define OPT_PS64 1
#endif
#ifndef OPT_PS8
#define OPT_PS8 1
#endif
#ifndef OPT_REM
#define OPT_REM 1
#endif
#include <Python.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#define TOL 1e-12
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#define MIN2(a, b) ((a) < (b) ? (a) : (b))
typedef struct Mem {
  struct Mem *next, *prev;
} Mem;
typedef struct {
  int n, ranks, domain, np, ng, rounds;
  const double *w;
  const int32_t *powner, *consumer, *groupjobs, *supplyorder;
  const int64_t *plen, *coff, *goff;
  double intra, cross, threshold;
  int64_t *ooff, *noff;
  int *opieces, *npieces, *first_consumer, *need_shift, *need_cache;
  uint64_t *need_bits;
  int cached_job, cached_count;
  int *work_order;
  int *placed_owner;
  uint64_t *placed_need;
  int64_t *placed_traffic;
  int *rank_caps;
  int *rank_offs;
  Mem *mem;
  jmp_buf failure;
  char *error;
  int error_size;
} Context;
static void fail(Context *c, const char *message) {
  if (c->error && c->error_size > 0)
    snprintf(c->error, (size_t)c->error_size, "%s", message);
  longjmp(c->failure, 1);
}
static void *alloc(Context *c, size_t count, size_t item) {
  if (item && count > (SIZE_MAX - sizeof(Mem)) / item)
    fail(c, "allocation size overflow");
  Mem *m = calloc(1, sizeof(Mem) + count * item);
  if (!m)
    fail(c, "native dispatch allocation failed");
  m->next = c->mem;
  if (m->next)
    m->next->prev = m;
  c->mem = m;
  return m + 1;
}
static void release(Context *c, void *p) {
  if (!p)
    return;
  Mem *m = ((Mem *)p) - 1;
  if (m->prev)
    m->prev->next = m->next;
  else
    c->mem = m->next;
  if (m->next)
    m->next->prev = m->prev;
  free(m);
}
static void cleanup(Context *c) {
  while (c->mem)
    release(c, c->mem + 1);
}
static double seconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
typedef struct {
  double v;
  int id;
} Pair;
static inline int pair_cmp(const void *a, const void *b) {
  const Pair *x = a, *y = b;
  if (x->v < y->v)
    return -1;
  if (x->v > y->v)
    return 1;
  return (x->id > y->id) - (x->id < y->id);
}
/* Small bucket orders avoid the indirect comparator calls in libc qsort. */
static void pair_down(Pair *a, int n, int at) {
  Pair value = a[at];
  while (2 * at + 1 < n) {
    int child = 2 * at + 1;
    if (child + 1 < n && pair_cmp(&a[child], &a[child + 1]) < 0)
      child++;
    if (pair_cmp(&value, &a[child]) >= 0)
      break;
    a[at] = a[child];
    at = child;
  }
  a[at] = value;
}
static void pair_sort(Pair *a, int n) {
  int ordered = 1;
  while (ordered < n && pair_cmp(a + ordered - 1, a + ordered) <= 0)
    ordered++;
  if (ordered == n)
    return;
  if (n - ordered <= 8) {
    for (int i = ordered; i < n; i++) {
      Pair key = a[i];
      int at = i;
      while (at && pair_cmp(&key, a + at - 1) < 0) {
        a[at] = a[at - 1];
        at--;
      }
      a[at] = key;
    }
    return;
  }
  if (ordered == 1) {
    int reversed = 1;
    while (reversed < n && a[reversed - 1].v >= a[reversed].v &&
           (a[reversed - 1].v != a[reversed].v ||
            a[reversed - 1].id <= a[reversed].id))
      reversed++;
    if (reversed == n) {
      for (int i = 0; i < n / 2; i++) {
        Pair tmp = a[i];
        a[i] = a[n - 1 - i];
        a[n - 1 - i] = tmp;
      }
      for (int start = 0; start < n;) {
        int end = start + 1;
        while (end < n && a[end].v == a[start].v)
          end++;
        for (int i = start, j = end - 1; i < j; i++, j--) {
          Pair tmp = a[i];
          a[i] = a[j];
          a[j] = tmp;
        }
        start = end;
      }
      return;
    }
  }
  if (n > 128) {
    Pair *scratch = malloc((size_t)n * sizeof(Pair));
    if (!scratch) {
      qsort(a, n, sizeof(Pair), pair_cmp);
      return;
    }
    uint64_t varying = 0, first_key;
    uint32_t varying_id = 0, first_id = (uint32_t)a[0].id;
    double first_value = a[0].v == 0 ? 0 : a[0].v;
    memcpy(&first_key, &first_value, sizeof(first_key));
    first_key =
        first_key >> 63 ? ~first_key : first_key ^ UINT64_C(0x8000000000000000);
    for (int i = 0; i < n; i++) {
      uint64_t key;
      double value = a[i].v == 0 ? 0 : a[i].v;
      memcpy(&key, &value, sizeof(key));
      key = key >> 63 ? ~key : key ^ UINT64_C(0x8000000000000000);
      varying |= key ^ first_key;
      varying_id |= (uint32_t)a[i].id ^ first_id;
    }
    Pair *src = a, *dst = scratch;
    for (int pass = 0; pass < 12; pass++) {
      if (!(((pass < 4 ? (uint64_t)varying_id : varying) >>
             ((pass < 4 ? pass : pass - 4) * 8)) &
            255))
        continue;
      size_t counts[256] = {0}, offsets[256];
      for (int i = 0; i < n; i++) {
        uint64_t key;
        if (pass < 4)
          key = (uint32_t)src[i].id ^ UINT32_C(0x80000000);
        else {
          double value = src[i].v == 0 ? 0 : src[i].v;
          memcpy(&key, &value, sizeof(key));
          key = key >> 63 ? ~key : key ^ UINT64_C(0x8000000000000000);
        }
        counts[(key >> ((pass < 4 ? pass : pass - 4) * 8)) & 255]++;
      }
      size_t offset = 0;
      for (int k = 0; k < 256; k++) {
        offsets[k] = offset;
        offset += counts[k];
      }
      for (int i = 0; i < n; i++) {
        uint64_t key;
        if (pass < 4)
          key = (uint32_t)src[i].id ^ UINT32_C(0x80000000);
        else {
          double value = src[i].v == 0 ? 0 : src[i].v;
          memcpy(&key, &value, sizeof(key));
          key = key >> 63 ? ~key : key ^ UINT64_C(0x8000000000000000);
        }
        dst[offsets[(key >> ((pass < 4 ? pass : pass - 4) * 8)) & 255]++] =
            src[i];
      }
      Pair *swap = src;
      src = dst;
      dst = swap;
    }
    if (src != a)
      memcpy(a, src, (size_t)n * sizeof(Pair));
    free(scratch);
    return;
  }
  for (int i = n / 2; i-- > 0;)
    pair_down(a, n, i);
  for (int end = n - 1; end > 0; end--) {
    Pair value = a[0];
    a[0] = a[end];
    a[end] = value;
    pair_down(a, end, 0);
  }
}
static int lex(const double *a, const double *b, int n) {
  for (int i = 0; i < n; i++) {
    if (a[i] < b[i])
      return -1;
    if (a[i] > b[i])
      return 1;
  }
  return 0;
}
typedef struct {
  double key[3];
  int count, id;
} Choice;
static int choice_cmp(const void *a, const void *b) {
  const Choice *x = a, *y = b;
  int order = lex(x->key, y->key, 3);
  if (order)
    return order;
  if (x->count != y->count)
    return x->count < y->count ? -1 : 1;
  return (x->id > y->id) - (x->id < y->id);
}

static void pair_insertion_sort(Pair *a, int n) {
  for (int i = 1; i < n; i++) {
    Pair value = a[i];
    int at = i;
    while (at && pair_cmp(&value, &a[at - 1]) < 0) {
      a[at] = a[at - 1];
      at--;
    }
    a[at] = value;
  }
}

typedef struct {
  Context *c;
  int b, nj, capacity, group_size, dirty_order, fast_winner;
  int *jobs, *owner, *counts, *caps, *refs;
  unsigned char *active;
  uint64_t *present, available, host_dirty;
  double packing_max, target, unit, virtual_unit, *loads, *packing, *bounds,
      *limits;
  int64_t *send, *recv, *vsend, *vrecv;
#ifdef OPT_PC
  int64_t send_total, virtual_total;
  uint64_t incoming_dst_dirty, vrow_dirty;
#endif
  int64_t *owned, *removed, *incoming, pending;
  double *peaks, *totals;
  uint64_t *incoming_sources;
  int64_t *incoming_totals;
  double *base_virtual;
  /* Scratch memory reused by every candidate rather than allocated per probe.
   */
  Pair *pairs, *asc, *order;
  Choice *choices;
#ifdef OPT_PS64
  int *choice_ids;
#endif
  int *gaps, *apos, *prefix_counts;
  double *prefix_loads, *prefix_bounds, *suffix_bounds;
  int exact_work, prefix_valid, all_scores, incoming_nnz, supply_cutoff;
  int demand_refresh, full_bad;
  double maximum_load;
  double *scratchloads, *independent, *scores;
} Stage;
#define REF(s, p, r)                                                           \
  ((s)->present                                                                \
       ? ((r) == (s)->b ? (s)->refs[p] : (int)(((s)->present[p] >> (r)) & 1))  \
       : (s)->refs[(size_t)(p) * ((s)->b + 1) + (r)])
static inline void edge(Stage *s, int src, int dst, int64_t amount) {
  if (src == dst)
    return;
  if (src == s->b || dst == s->b) {
    s->vsend[src] += amount;
    s->vrecv[dst] += amount;
#ifdef OPT_PC
    s->virtual_total += amount;
#endif
  } else {
    s->send[src] += amount;
    s->recv[dst] += amount;
#ifdef OPT_PC
    s->send_total += amount;
#endif
  }
}
static int consumer_at(const Context *c, int p, int64_t e) {
  return c->first_consumer ? c->first_consumer[p] + (int)(e - c->coff[p])
                           : c->consumer[e];
}
static const int *needed_pieces(Context *c, int job, int *count) {
  if (!c->need_bits) {
    *count = (int)(c->noff[job + 1] - c->noff[job]);
    return c->npieces + c->noff[job];
  }
  if (c->cached_job != job) {
    c->cached_job = job;
    int count = 0;
    for (int64_t w = c->noff[job]; w < c->noff[job + 1]; w++) {
      uint64_t bits = c->need_bits[w];
      int base = c->need_shift[job] + (int)(w - c->noff[job]) * 64;
      if (bits == UINT64_MAX) {
        for (int bit = 0; bit < 64; bit++)
          c->need_cache[count + bit] = base + bit;
        count += 64;
      } else
        while (bits) {
          c->need_cache[count++] = base + __builtin_ctzll(bits);
          bits &= bits - 1;
        }
    }
    c->cached_count = count;
  }
  *count = c->cached_count;
  return c->need_cache;
}
static void index_pieces(Context *c) {
  for (int j = 0; j < c->n; j++) {
    c->ooff[j + 1] += c->ooff[j];
    c->noff[j + 1] += c->noff[j];
  }
  c->opieces = alloc(c, (size_t)c->ooff[c->n], sizeof(int));
  if (!c->first_consumer)
    c->npieces = alloc(c, (size_t)c->noff[c->n], sizeof(int));
  int64_t *a = alloc(c, c->n, sizeof(int64_t)),
          *b = alloc(c, c->n, sizeof(int64_t));
  memcpy(a, c->ooff, c->n * sizeof(int64_t));
  memcpy(b, c->noff, c->n * sizeof(int64_t));
  for (int p = 0; p < c->np; p++) {
    c->opieces[a[c->powner[p]]++] = p;
    for (int64_t e = c->coff[p]; !c->first_consumer && e < c->coff[p + 1];
         e++) {
      int j = consumer_at(c, p, e);
      if (j != c->powner[p])
        c->npieces[b[j]++] = p;
    }
  }
  release(c, a);
  release(c, b);
  if (c->first_consumer) {
    /* Sweep interval endpoints into compact per-job piece bitsets. */
    int words = (c->np + 63) / 64;
    uint64_t *active = alloc(c, words, sizeof(uint64_t));
    int *begin = alloc(c, c->n + 1, sizeof(int)),
        *end = alloc(c, c->n + 1, sizeof(int));
    int *next_begin = alloc(c, c->np, sizeof(int)),
        *next_end = alloc(c, c->np, sizeof(int));
    for (int p = 0; p < c->np; p++)
      if (c->coff[p + 1] > c->coff[p]) {
        int lo = c->first_consumer[p],
            hi = lo + (int)(c->coff[p + 1] - c->coff[p]);
        next_begin[p] = begin[lo];
        begin[lo] = p + 1;
        next_end[p] = end[hi];
        end[hi] = p + 1;
      }
    c->need_shift = alloc(c, c->n, sizeof(int));
    c->need_cache = alloc(c, c->np, sizeof(int));
    c->cached_job = -1;
    size_t capacity = MAX2(1024, (size_t)c->n * 2), used = 0;
    c->need_bits = alloc(c, capacity, sizeof(uint64_t));
    int first = words, last = 0;
    c->noff[0] = 0;
    for (int j = 0; j < c->n; j++) {
      for (int k = end[j]; k; k = next_end[k - 1]) {
        int p = k - 1;
        active[p / 64] &= ~(UINT64_C(1) << (p % 64));
      }
      for (int k = begin[j]; k; k = next_begin[k - 1]) {
        int p = k - 1, w = p / 64;
        active[w] |= UINT64_C(1) << (p % 64);
        first = MIN2(first, w);
        last = MAX2(last, w + 1);
      }
      while (last && !active[last - 1])
        last--;
      if (!last)
        first = words;
      else
        while (first < last && !active[first])
          first++;
      size_t kept = last ? last - first : 0;
      if (used + kept > capacity) {
        capacity = MAX2(capacity * 2, used + kept);
        uint64_t *grown = alloc(c, capacity, sizeof(uint64_t));
        memcpy(grown, c->need_bits, used * sizeof(uint64_t));
        release(c, c->need_bits);
        c->need_bits = grown;
      }
      c->need_shift[j] = first * 64;
      if (kept)
        memcpy(c->need_bits + used, active + first, kept * sizeof(uint64_t));
      for (int64_t e = c->ooff[j]; e < c->ooff[j + 1]; e++) {
        int p = c->opieces[e], w = p / 64;
        if (kept && w >= first && w < last)
          c->need_bits[used + w - first] &= ~(UINT64_C(1) << (p % 64));
      }
      used += kept;
      c->noff[j + 1] = (int64_t)used;
    }
    release(c, active);
    release(c, begin);
    release(c, end);
    release(c, next_begin);
    release(c, next_end);
  }
}
static Stage *stage_new(Context *c, int *jobs, int nj, int b, int group_size,
                        double unit, double virtual_unit) {
  Stage *s = alloc(c, 1, sizeof(Stage));
  s->c = c;
  s->jobs = jobs;
  s->nj = nj;
  s->b = b;
  s->dirty_order = -2;
  int base_cap = nj / b, rem = nj % b;
  s->capacity = base_cap + (rem ? 1 : 0);
  int envelope_only = group_size == 0;
  s->group_size = envelope_only ? 1 : group_size;
  s->unit = unit;
  s->virtual_unit = virtual_unit;
#define NEW(field, count, type)                                                \
  s->field = alloc(c, (size_t)(count), sizeof(type))
  NEW(owner, envelope_only ? 0 : c->n, int);
  for (int j = 0; !envelope_only && j < c->n; j++)
    s->owner[j] = -1;
  s->exact_work = 1;
  for (int i = 0; i < nj; i++) {
    if (c->w[jobs[i]] != floor(c->w[jobs[i]]))
      s->exact_work = 0;
    if (!envelope_only)
      s->owner[jobs[i]] = b;
    s->target += c->w[jobs[i]];
  }
  if (s->target > 0x1p45 || s->target > 0x1p53 / b || (b & (b - 1)))
    s->exact_work = 0;
  s->target /= b;
  NEW(counts, b, int);
  NEW(caps, b, int);
  for (int r = 0; r < b; r++)
    s->caps[r] = base_cap + (r < rem ? 1 : 0);
  NEW(loads, b, double);
  NEW(refs, envelope_only ? 0 : (size_t)c->np * (b <= 64 ? 1 : b + 1), int);
  NEW(active, envelope_only ? 0 : c->np, unsigned char);
  if (b <= 64 && !envelope_only) {
    NEW(present, c->np, uint64_t);
    uint64_t avail = 0;
    for (int r = 0; r < b; r++)
      if (s->caps[r] > 0)
        avail |= UINT64_C(1) << r;
    s->available = avail;
  }
  NEW(packing, (size_t)b * s->capacity, double);
  NEW(bounds, b, double);
  NEW(limits, b, double);
  for (int r = 0; r < b; r++)
    s->limits[r] = s->target / s->group_size;
  NEW(send, b + 1, int64_t);
  NEW(recv, b + 1, int64_t);
  NEW(vsend, b + 1, int64_t);
  NEW(vrecv, b + 1, int64_t);
  NEW(owned, b, int64_t);
  NEW(removed, b, int64_t);
  NEW(incoming, (size_t)b * (b + 1), int64_t);
  if (b <= 64) {
    NEW(incoming_sources, b, uint64_t);
    NEW(incoming_totals, b, int64_t);
    NEW(base_virtual, b, double);
  }
  NEW(peaks, b, double);
  NEW(totals, b, double);
  NEW(pairs, MAX2(nj, b), Pair);
  NEW(asc, b, Pair);
  for (int r = 0; r < b; r++)
    s->asc[r].id = r;
  NEW(order, b, Pair);
  NEW(choices, b, Choice);
  for (int r = 0; r < b; r++)
    s->choices[r].id = r;
#ifdef OPT_PS64
  NEW(choice_ids, b, int);
  for (int r = 0; r < b; r++)
    s->choice_ids[r] = r;
#endif
  NEW(gaps, b, int);
  NEW(prefix_counts, (b + 1), int);
  NEW(prefix_loads, (b + 1), double);
  NEW(prefix_bounds, (b + 1), double);
  NEW(suffix_bounds, (b + 1), double);
  NEW(apos, b, int);
  NEW(scratchloads, b, double);
  NEW(independent, b, double);
  NEW(scores, b, double);
#undef NEW
  s->demand_refresh = 1;
  for (int r = 0; r < b; r++)
    if (s->caps[r] == 0 && s->target != 0)
      s->full_bad = 1;
  if (envelope_only)
    return s;
  for (int p = 0; p < c->np; p++)
    if (s->owner[c->powner[p]] >= 0) {
      int n = (int)(c->coff[p + 1] - c->coff[p]);
      if (nj != c->n) {
        n = 0;
        for (int64_t e = c->coff[p]; e < c->coff[p + 1]; e++)
          n += s->owner[consumer_at(c, p, e)] >= 0;
      }
      if (n) {
        s->active[p] = 1;
        s->refs[s->present ? (size_t)p : (size_t)p * (b + 1) + b] = n;
      }
    }
  return s;
}
static void stage_free(Stage *s) {
  Context *c = s->c;
#define FREE(f) release(c, s->f)
  FREE(owner);
  FREE(counts);
  FREE(caps);
  FREE(loads);
  FREE(refs);
  FREE(active);
  FREE(present);
  FREE(packing);
  FREE(bounds);
  FREE(limits);
  FREE(send);
  FREE(recv);
  FREE(vsend);
  FREE(vrecv);
  FREE(owned);
  FREE(removed);
  FREE(incoming);
  FREE(peaks);
  FREE(incoming_sources);
  FREE(incoming_totals);
  FREE(base_virtual);
  FREE(totals);
  FREE(pairs);
  FREE(asc);
  FREE(order);
  FREE(choices);
#ifdef OPT_PS64
  FREE(choice_ids);
#endif
  FREE(gaps);
  FREE(prefix_counts);
  FREE(prefix_loads);
  FREE(prefix_bounds);
  FREE(suffix_bounds);
  FREE(apos);
  FREE(scratchloads);
  FREE(independent);
  FREE(scores);
#undef FREE
  release(c, s);
}
static int self_consumer(Context *c, int p, int j) {
  if (c->first_consumer)
    return j >= c->first_consumer[p] &&
           j < c->first_consumer[p] + c->coff[p + 1] - c->coff[p];
  int64_t lo = c->coff[p], hi = c->coff[p + 1];
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (consumer_at(c, p, mid) < j)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < c->coff[p + 1] && consumer_at(c, p, lo) == j;
}
typedef enum {
  ASSIGN_FULL,
  ASSIGN_GROUP_MEMBER,
  ASSIGN_GROUP_LAST
} AssignmentMode;
static void assign_one(Stage *s, int job, int dst, AssignmentMode mode) {
  Context *c = s->c;
  int src = s->owner[job], b = s->b;
  if (src != b || dst < 0 || dst >= b || s->counts[dst] >= s->caps[dst])
    fail(c, "invalid native placement");
  if (mode != ASSIGN_FULL)
    goto record;
  /* Exact piece reference counts support arbitrary dependency masks. */
  for (int64_t e = c->ooff[job]; e < c->ooff[job + 1]; e++) {
    int p = c->opieces[e];
    if (!s->active[p])
      continue;
    int64_t length = c->plen[p];
    if (s->present) {
      uint64_t mask = s->present[p];
      while (mask) {
        int r = __builtin_ctzll(mask);
        mask &= mask - 1;
        edge(s, src, r, -length);
      }
      if (REF(s, p, b))
        edge(s, src, b, -length);
    } else {
      for (int r = 0; r <= b; r++)
        if (REF(s, p, r))
          edge(s, src, r, -length);
    }
    if (self_consumer(c, p, job)) {
      if (s->present) {
        s->refs[p]--;
        s->present[p] |= UINT64_C(1) << dst;
      } else {
        s->refs[(size_t)p * (b + 1) + src]--;
        s->refs[(size_t)p * (b + 1) + dst]++;
      }
    }
    if (s->present) {
      uint64_t mask = s->present[p];
      while (mask) {
        int r = __builtin_ctzll(mask);
        mask &= mask - 1;
        edge(s, dst, r, length);
      }
      if (REF(s, p, b))
        edge(s, dst, b, length);
    } else {
      for (int r = 0; r <= b; r++)
        if (REF(s, p, r))
          edge(s, dst, r, length);
    }
  }
  int need_count;
  const int *needs = needed_pieces(c, job, &need_count);
  for (int e = 0; e < need_count; e++) {
    int p = needs[e];
    if (!s->active[p])
      continue;
    int owner = s->owner[c->powner[p]];
    if (REF(s, p, src) == 1)
      edge(s, owner, src, -c->plen[p]);
    if (REF(s, p, dst) == 0)
      edge(s, owner, dst, c->plen[p]);
    if (s->present) {
      s->refs[p]--;
      s->present[p] |= UINT64_C(1) << dst;
    } else {
      s->refs[(size_t)p * (b + 1) + src]--;
      s->refs[(size_t)p * (b + 1) + dst]++;
    }
  }
record:
  s->owner[job] = dst;
  if (s->group_size > 1) {
    double *a = s->packing + (size_t)dst * s->capacity;
    int n = s->counts[dst], pos = n;
    while (pos && a[pos - 1] > -c->w[job]) {
      a[pos] = a[pos - 1];
      pos--;
    }
    a[pos] = -c->w[job];
    n++;
    if (mode != ASSIGN_GROUP_MEMBER) {
      double target = s->target / s->group_size, bound = s->bounds[dst],
             limit = s->limits[dst];
      int first = mode == ASSIGN_FULL ? pos : 0;
      for (int i =
               ((first + s->group_size - 1) / s->group_size) * s->group_size;
           i < n; i += s->group_size)
        bound = MAX2(bound, -a[i] * (i / s->group_size + 1));
      for (int count =
               ((first + s->group_size) / s->group_size) * s->group_size;
           count <= n; count += s->group_size) {
        double t = target / (count / s->group_size + 1);
        if (-a[count - 1] > t)
          limit = MIN2(limit, t);
      }
      s->bounds[dst] = bound;
      s->packing_max = MAX2(s->packing_max, bound);
      s->limits[dst] = limit;
    }
  }
  s->counts[dst]++;
  if (s->present)
    s->host_dirty |= UINT64_C(1) << dst;
  if (s->present && s->counts[dst] == s->caps[dst])
    s->available &= ~(UINT64_C(1) << dst);
  s->loads[dst] += c->w[job];
  s->maximum_load = MAX2(s->maximum_load, s->loads[dst]);
  if (s->counts[dst] == s->caps[dst] && s->loads[dst] != s->target)
    s->full_bad = 1;
  if (s->dirty_order == -1)
    s->dirty_order = dst;
  else if (s->dirty_order != dst)
    s->dirty_order = -2;
}
/* Commit a fixed group together; each shared dependency is updated once. */
static void assign_group(Stage *s, const int *jobs, int n, int dst) {
  Context *c = s->c;
  if (n < 2 || !c->need_bits || !s->present) {
    for (int i = 0; i < n; i++)
      assign_one(s, jobs[i], dst, ASSIGN_FULL);
    return;
  }
  int words = (c->np + 63) / 64, first = words, last = 0;
  uint64_t *touched = alloc(c, words, sizeof(uint64_t));
  int first_job = c->n, last_job = 0;
  for (int i = 0; i < n; i++) {
    first_job = MIN2(first_job, jobs[i]);
    last_job = MAX2(last_job, jobs[i] + 1);
  }
  int span = last_job - first_job;
  int *members = alloc(c, (size_t)span + 1, sizeof(int));
  for (int i = 0; i < n; i++) {
    int j = jobs[i], shift = c->need_shift[j] / 64;
    members[j - first_job + 1] = 1;
    for (int64_t w = c->noff[j]; w < c->noff[j + 1]; w++) {
      int word = shift + (int)(w - c->noff[j]);
      touched[word] |= c->need_bits[w];
      first = MIN2(first, word);
      last = MAX2(last, word + 1);
    }
    for (int64_t e = c->ooff[j]; e < c->ooff[j + 1]; e++) {
      int p = c->opieces[e], word = p / 64;
      touched[word] |= UINT64_C(1) << (p % 64);
      first = MIN2(first, word);
      last = MAX2(last, word + 1);
    }
  }
  for (int j = 0; j < span; j++)
    members[j + 1] += members[j];
  uint64_t dstbit = UINT64_C(1) << dst;
  for (int word = first; word < last; word++) {
    uint64_t bits = touched[word];
    while (bits) {
      int p = word * 64 + __builtin_ctzll(bits);
      bits &= bits - 1;
      if (!s->active[p])
        continue;
      int lo = c->first_consumer[p],
          hi = lo + (int)(c->coff[p + 1] - c->coff[p]);
      int removed = members[MAX2(0, MIN2(span, hi - first_job))] -
                    members[MAX2(0, MIN2(span, lo - first_job))];
      int job = c->powner[p];
      int oldowner = s->owner[job],
          owner =
              job >= first_job && job < last_job &&
                      members[job - first_job + 1] != members[job - first_job]
                  ? dst
                  : oldowner;
      uint64_t old = s->present[p], next = old | (removed ? dstbit : 0);
      int before = s->refs[p], after = before - removed;
      int64_t length = c->plen[p];
      if (owner != oldowner) {
        uint64_t mask = old;
        while (mask) {
          int r = __builtin_ctzll(mask);
          mask &= mask - 1;
          edge(s, oldowner, r, -length);
        }
        if (before)
          edge(s, oldowner, s->b, -length);
        mask = next;
        while (mask) {
          int r = __builtin_ctzll(mask);
          mask &= mask - 1;
          edge(s, owner, r, length);
        }
        if (after)
          edge(s, owner, s->b, length);
      } else {
        if (removed && !(old & dstbit))
          edge(s, owner, dst, length);
        if (before && !after)
          edge(s, owner, s->b, -length);
      }
      s->present[p] = next;
      s->refs[p] = after;
    }
  }
  release(c, touched);
  release(c, members);
  for (int i = 0; i < n; i++)
    assign_one(s, jobs[i], dst,
               i + 1 == n ? ASSIGN_GROUP_LAST : ASSIGN_GROUP_MEMBER);
}
static double packing_ratio(Stage *s, int rank, const int *jobs, int nj) {
  if (s->group_size == 1 || s->target == 0)
    return 0;
  double maximum = s->packing_max;
  if (nj == 1 && maximum <= s->target / s->group_size &&
      s->c->w[jobs[0]] <= s->limits[rank])
    return 0;
  /* jobs are in descending workload order, as is the existing packing. */
  int n = s->counts[rank], old = 0, added = 0;
  const double *existing = s->packing + (size_t)rank * s->capacity;
  double bound = maximum;
  if (nj == 1) {
    double weight = s->c->w[jobs[0]];
    int left = 0, right = n;
    while (left < right) {
      int mid = (left + right) / 2;
      if (existing[mid] < -weight)
        left = mid + 1;
      else
        right = mid;
    }
    /* Only every group_size-th order statistic enters the heavy bound. */
    int start = ((left + s->group_size - 1) / s->group_size) * s->group_size;
    for (int i = start, k = start / s->group_size + 1; i <= n;
         i += s->group_size, k++) {
      double value = i == left ? weight : -existing[i - (i > left)];
      bound = MAX2(bound, value * k);
    }
  } else {
    int next = 0, k = 1;
    for (int i = 0; i < n + nj; i++) {
      double weight;
      if (added == nj || (old < n && -existing[old] >= s->c->w[jobs[added]]))
        weight = -existing[old++];
      else
        weight = s->c->w[jobs[added++]];
      if (i == next) {
        bound = MAX2(bound, weight * k);
        k++;
        next += s->group_size;
      }
    }
  }
  return bound / (s->target / s->group_size);
}
static double density(double target, double load, int gap) {
  return gap ? (target - load) / gap
             : (load < target   ? INFINITY
                : load > target ? -INFINITY
                                : 0);
}
static double bound(int count, double load, double goal, int ns,
                    const double *low, const double *high, int offset) {
  count = MIN2(count, ns);
  /* A negative offset selects the complementary chunk prefix. */
  double available =
      (offset < 0 || !high)
          ? low[ns] - low[ns - count]
          : (offset ? high[count + offset] - high[offset] : high[count]);
  double upper = load + available;
  double lo = load + low[count] - goal, hi = goal - upper;
  if (lo <= goal * TOL)
    lo = 0;
  if (hi <= upper * TOL)
    hi = 0;
  return MAX2(0, MAX2(lo, hi));
}
typedef struct {
  int base, generation, *counts, *stamp;
  double *sums, *original;
} SequenceSupply;
static double sequence_prefix(SequenceSupply *tree, double *low, int k) {
  if (!tree->base || tree->stamp[k] == tree->generation)
    return low[k];
  int at = 1, remaining = k, width = tree->base, start = 0;
  double total = 0;
  while (remaining && at < tree->base) {
    if (tree->counts[at] == width) {
      total += tree->original[start + remaining] - tree->original[start];
      remaining = 0;
      break;
    }
    width /= 2;
    int left = 2 * at;
    if (remaining >= tree->counts[left]) {
      remaining -= tree->counts[left];
      total += tree->sums[left];
      at = left + 1;
      start += width;
    } else
      at = left;
  }
  if (remaining)
    total += tree->sums[at];
  tree->stamp[k] = tree->generation;
  low[k] = total;
  return total;
}
static double required(Stage *s, const int *counts, const double *loads, int ns,
                       double *low, const double *high, SequenceSupply *tree) {
  int b = s->b;
  s->demand_refresh = 1;
  for (int r = 0; r < b; r++)
    if (counts[r] > s->caps[r])
      return INFINITY;
  if (s->target == 0)
    return 0;
  double answer = 0;
  for (int r = 0; r < b; r++) {
    int gap = s->caps[r] - counts[r];
    s->gaps[r] = gap;
    sequence_prefix(tree, low, MIN2(gap, ns));
    sequence_prefix(tree, low, ns - MIN2(gap, ns));
    answer = MAX2(answer, bound(gap, loads[r], s->target, ns, low, high, 0));
    if (answer > 0)
      return answer;
  }
  for (int direction = -1; direction <= 1; direction += 2) {
    for (int r = 0; r < b; r++)
      s->order[r] =
          (Pair){direction * density(s->target, loads[r], s->gaps[r]), r};
    pair_sort(s->order, b);
    int needed = 0;
    double current = 0;
    for (int i = 0; i < b - 1; i++) {
      int r = s->order[i].id;
      needed += s->gaps[r];
      current += loads[r];
      if (i > 0) {
        sequence_prefix(tree, low, MIN2(needed, ns));
        sequence_prefix(tree, low, ns - MIN2(needed, ns));
        answer = MAX2(answer, bound(needed, current, (i + 1) * s->target, ns,
                                    low, high, 0));
      }
      if (answer > 0)
        return answer;
    }
  }
  return answer;
}
#if defined(OPT_PC) && defined(__x86_64__) && defined(__GNUC__)
static __attribute__((target("avx512f,avx512dq"))) void
pending_costs_avx512_finish(Stage *s, int b, int64_t ot, int64_t rt,
                            int64_t send_total, int64_t virtual_total) {
  double unit = s->unit, vunit = s->virtual_unit;
  const __m512d v_unit = _mm512_set1_pd(unit);
  const __m512d v_vunit = _mm512_set1_pd(vunit);
  double largest = -INFINITY, second = -INFINITY;
  int largest_rank = -1;
  __m512d v_second = _mm512_set1_pd(-INFINITY);
  for (int r = 0; r < b; r += 8) {
    __m512i vs = _mm512_sub_epi64(
        _mm512_loadu_si512((const void *)(s->vsend + r)),
        _mm512_loadu_si512((const void *)(s->removed + r)));
    __m512i owned_v = _mm512_loadu_si512((const void *)(s->owned + r));
    __m512i vr = _mm512_sub_epi64(
        _mm512_loadu_si512((const void *)(s->vrecv + r)), owned_v);
    __m512d bv =
        _mm512_mul_pd(_mm512_cvtepi64_pd(_mm512_max_epi64(vs, vr)), v_vunit);
    _mm512_storeu_pd(s->base_virtual + r, bv);
    __m512i sn = _mm512_loadu_si512((const void *)(s->send + r));
    __m512i rc = _mm512_add_epi64(
        _mm512_loadu_si512((const void *)(s->recv + r)), owned_v);
    __m512d val = _mm512_add_pd(
        _mm512_mul_pd(_mm512_cvtepi64_pd(_mm512_max_epi64(sn, rc)), v_unit),
        bv);
    __mmask8 gt = _mm512_cmp_pd_mask(val, v_second, _CMP_GT_OQ);
    if (gt) {
      double vals[8];
      _mm512_storeu_pd(vals, val);
      unsigned m = (unsigned)gt;
      while (m) {
        int k = __builtin_ctz(m);
        m &= m - 1;
        double v = vals[k];
        if (v > largest) {
          second = largest;
          largest = v;
          largest_rank = r + k;
        } else if (v > second) {
          second = v;
        }
      }
      v_second = _mm512_set1_pd(second);
    }
  }
  const int64_t *vrow = s->incoming + (size_t)b * b;
  const __m512i v_ot = _mm512_set1_epi64(ot);
  const __m512i v_pend = _mm512_set1_epi64(s->pending);
  const __m512i v_vsend_b = _mm512_set1_epi64(s->vsend[b] - ot);
  const __m512i v_vrecv_b = _mm512_set1_epi64(s->vrecv[b] - rt + s->pending);
  const __m512i v_send_tot = _mm512_set1_epi64(send_total);
  const __m512i v_vtot_base = _mm512_set1_epi64(virtual_total + s->pending);
  const __m512d v_largest = _mm512_set1_pd(largest);
  const __m512d v_second_d = _mm512_set1_pd(second);
  const __m512d v_inf = _mm512_set1_pd(INFINITY);
  uint64_t avail = s->available;
  uint64_t inc_dirty = s->incoming_dst_dirty;
  uint64_t vrow_dirty = s->vrow_dirty;
  for (int dst = 0; dst < b; dst += 8) {
    unsigned av8 = (unsigned)((avail >> dst) & 255);
    if (!av8) {
      _mm512_storeu_pd(s->peaks + dst, v_inf);
      _mm512_storeu_pd(s->totals + dst, v_inf);
      continue;
    }
    unsigned vr8 = (unsigned)((vrow_dirty >> dst) & 255);
    __m512i vadd = vr8 ? _mm512_loadu_si512((const void *)(vrow + dst))
                       : _mm512_setzero_si512();
    __m512i vp_i = _mm512_max_epi64(_mm512_add_epi64(v_vsend_b, vadd), v_vrecv_b);
    __m512d peak = _mm512_mul_pd(_mm512_cvtepi64_pd(vp_i), v_vunit);
    __m512d base_pk = v_largest;
    if (largest_rank >= dst && largest_rank < dst + 8) {
      __mmask8 lm = (__mmask8)(1u << (largest_rank - dst));
      base_pk = _mm512_mask_blend_pd(lm, v_largest, v_second_d);
    }
    peak = _mm512_max_pd(peak, base_pk);
    __m512i owned_v = _mm512_loadu_si512((const void *)(s->owned + dst));
    __m512i sent = _mm512_sub_epi64(v_ot, owned_v);
    unsigned id8 = (unsigned)((inc_dirty >> dst) & 255);
    __m512i recvd =
        id8 ? _mm512_loadu_si512((const void *)(s->incoming_totals + dst))
            : _mm512_setzero_si512();
    __m512i ls = _mm512_max_epi64(
        _mm512_add_epi64(_mm512_loadu_si512((const void *)(s->send + dst)), sent),
        _mm512_add_epi64(_mm512_loadu_si512((const void *)(s->recv + dst)),
                         recvd));
    __m512i lv = _mm512_max_epi64(
        _mm512_add_epi64(
            _mm512_sub_epi64(_mm512_loadu_si512((const void *)(s->vsend + dst)),
                             _mm512_loadu_si512((const void *)(s->removed + dst))),
            v_pend),
        _mm512_add_epi64(
            _mm512_sub_epi64(_mm512_loadu_si512((const void *)(s->vrecv + dst)),
                             owned_v),
            vadd));
    __m512d local = _mm512_add_pd(_mm512_mul_pd(_mm512_cvtepi64_pd(ls), v_unit),
                                  _mm512_mul_pd(_mm512_cvtepi64_pd(lv), v_vunit));
    peak = _mm512_max_pd(peak, local);
    __m512i tot_s = _mm512_add_epi64(_mm512_add_epi64(v_send_tot, sent), recvd);
    __m512i tot_v = _mm512_add_epi64(v_vtot_base, vadd);
    __m512d total =
        _mm512_add_pd(_mm512_mul_pd(_mm512_cvtepi64_pd(tot_s), v_unit),
                      _mm512_mul_pd(_mm512_cvtepi64_pd(tot_v), v_vunit));
    if (av8 != 255) {
      __mmask8 am = (__mmask8)av8;
      peak = _mm512_mask_blend_pd(am, v_inf, peak);
      total = _mm512_mask_blend_pd(am, v_inf, total);
    }
    _mm512_storeu_pd(s->peaks + dst, peak);
    _mm512_storeu_pd(s->totals + dst, total);
    unsigned dirty_av = id8 & av8;
    while (dirty_av) {
      int k = __builtin_ctz(dirty_av);
      dirty_av &= dirty_av - 1;
      int d = dst + k;
      uint64_t mask = s->incoming_sources[d] & ~(UINT64_C(1) << d);
      if (!mask)
        continue;
      const int64_t *add = s->incoming + d;
      double pk = s->peaks[d];
      while (mask) {
        int r = __builtin_ctzll(mask);
        int64_t send_r = s->send[r] + add[(size_t)r * b];
        if (send_r > s->recv[r] + s->owned[r]) {
          double value = (double)send_r * unit + s->base_virtual[r];
          pk = MAX2(pk, value);
        }
        mask &= mask - 1;
      }
      s->peaks[d] = pk;
    }
  }
}
static inline __attribute__((target("avx2"))) __m256d
pc_i64_to_pd(__m256i x) {
  const __m256i bias = _mm256_set1_epi64x(INT64_C(0x4338000000000000));
  const __m256d sub = _mm256_set1_pd(6755399441055744.0);
  return _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(x, bias)), sub);
}
static inline __attribute__((target("avx2"))) __m256i
pc_max_epi64(__m256i a, __m256i b) {
  return _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
}
static __attribute__((target("avx2"))) void
pending_costs_avx2_finish(Stage *s, int b, int64_t ot, int64_t rt,
                          int64_t send_total, int64_t virtual_total) {
  double unit = s->unit, vunit = s->virtual_unit;
  const __m256d v_unit = _mm256_set1_pd(unit);
  const __m256d v_vunit = _mm256_set1_pd(vunit);
  double largest = -INFINITY, second = -INFINITY;
  int largest_rank = -1;
  __m256d v_second = _mm256_set1_pd(-INFINITY);
  for (int r = 0; r < b; r += 4) {
    __m256i vs = _mm256_sub_epi64(
        _mm256_loadu_si256((const __m256i *)(s->vsend + r)),
        _mm256_loadu_si256((const __m256i *)(s->removed + r)));
    __m256i owned_v = _mm256_loadu_si256((const __m256i *)(s->owned + r));
    __m256i vr = _mm256_sub_epi64(
        _mm256_loadu_si256((const __m256i *)(s->vrecv + r)), owned_v);
    __m256d bv = _mm256_mul_pd(pc_i64_to_pd(pc_max_epi64(vs, vr)), v_vunit);
    _mm256_storeu_pd(s->base_virtual + r, bv);
    __m256i sn = _mm256_loadu_si256((const __m256i *)(s->send + r));
    __m256i rc = _mm256_add_epi64(
        _mm256_loadu_si256((const __m256i *)(s->recv + r)), owned_v);
    __m256d val =
        _mm256_add_pd(_mm256_mul_pd(pc_i64_to_pd(pc_max_epi64(sn, rc)), v_unit),
                      bv);
    __m256d cmp = _mm256_cmp_pd(val, v_second, _CMP_GT_OQ);
    if (_mm256_movemask_pd(cmp)) {
      double vals[4];
      _mm256_storeu_pd(vals, val);
      for (int k = 0; k < 4; k++) {
        double v = vals[k];
        if (v > largest) {
          second = largest;
          largest = v;
          largest_rank = r + k;
        } else if (v > second) {
          second = v;
        }
      }
      v_second = _mm256_set1_pd(second);
    }
  }
  const int64_t *vrow = s->incoming + (size_t)b * b;
  const __m256i v_ot = _mm256_set1_epi64x(ot);
  const __m256i v_pend = _mm256_set1_epi64x(s->pending);
  const __m256i v_vsend_b = _mm256_set1_epi64x(s->vsend[b] - ot);
  const __m256i v_vrecv_b = _mm256_set1_epi64x(s->vrecv[b] - rt + s->pending);
  const __m256i v_send_tot = _mm256_set1_epi64x(send_total);
  const __m256i v_vtot_base = _mm256_set1_epi64x(virtual_total + s->pending);
  const __m256d v_largest = _mm256_set1_pd(largest);
  uint64_t avail = s->available;
  uint64_t inc_dirty = s->incoming_dst_dirty;
  uint64_t vrow_dirty = s->vrow_dirty;
  for (int dst = 0; dst < b; dst += 4) {
    unsigned av4 = (unsigned)((avail >> dst) & 15);
    if (!av4) {
      __m256d inf4 = _mm256_set1_pd(INFINITY);
      _mm256_storeu_pd(s->peaks + dst, inf4);
      _mm256_storeu_pd(s->totals + dst, inf4);
      continue;
    }
    unsigned vr4 = (unsigned)((vrow_dirty >> dst) & 15);
    __m256i vadd = vr4 ? _mm256_loadu_si256((const __m256i *)(vrow + dst))
                       : _mm256_setzero_si256();
    __m256i vp_i = pc_max_epi64(_mm256_add_epi64(v_vsend_b, vadd), v_vrecv_b);
    __m256d peak = _mm256_mul_pd(pc_i64_to_pd(vp_i), v_vunit);
    __m256d base_pk = v_largest;
    if (largest_rank >= dst && largest_rank < dst + 4) {
      double tmp[4] = {largest, largest, largest, largest};
      tmp[largest_rank - dst] = second;
      base_pk = _mm256_loadu_pd(tmp);
    }
    peak = _mm256_max_pd(peak, base_pk);
    __m256i owned_v = _mm256_loadu_si256((const __m256i *)(s->owned + dst));
    __m256i sent = _mm256_sub_epi64(v_ot, owned_v);
    unsigned id4 = (unsigned)((inc_dirty >> dst) & 15);
    __m256i recvd =
        id4 ? _mm256_loadu_si256((const __m256i *)(s->incoming_totals + dst))
            : _mm256_setzero_si256();
    __m256i ls = pc_max_epi64(
        _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(s->send + dst)),
                         sent),
        _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(s->recv + dst)),
                         recvd));
    __m256i lv = pc_max_epi64(
        _mm256_add_epi64(
            _mm256_sub_epi64(
                _mm256_loadu_si256((const __m256i *)(s->vsend + dst)),
                _mm256_loadu_si256((const __m256i *)(s->removed + dst))),
            v_pend),
        _mm256_add_epi64(
            _mm256_sub_epi64(
                _mm256_loadu_si256((const __m256i *)(s->vrecv + dst)), owned_v),
            vadd));
    __m256d local = _mm256_add_pd(_mm256_mul_pd(pc_i64_to_pd(ls), v_unit),
                                  _mm256_mul_pd(pc_i64_to_pd(lv), v_vunit));
    peak = _mm256_max_pd(peak, local);
    __m256i tot_s = _mm256_add_epi64(_mm256_add_epi64(v_send_tot, sent), recvd);
    __m256i tot_v = _mm256_add_epi64(v_vtot_base, vadd);
    __m256d total = _mm256_add_pd(_mm256_mul_pd(pc_i64_to_pd(tot_s), v_unit),
                                  _mm256_mul_pd(pc_i64_to_pd(tot_v), v_vunit));
    _mm256_storeu_pd(s->peaks + dst, peak);
    _mm256_storeu_pd(s->totals + dst, total);
    unsigned dirty_av = id4 & av4;
    while (dirty_av) {
      int k = __builtin_ctz(dirty_av);
      dirty_av &= dirty_av - 1;
      int d = dst + k;
      uint64_t mask = s->incoming_sources[d] & ~(UINT64_C(1) << d);
      if (!mask)
        continue;
      const int64_t *add = s->incoming + d;
      double pk = s->peaks[d];
      while (mask) {
        int r = __builtin_ctzll(mask);
        int64_t send_r = s->send[r] + add[(size_t)r * b];
        if (send_r > s->recv[r] + s->owned[r]) {
          double value = (double)send_r * unit + s->base_virtual[r];
          pk = MAX2(pk, value);
        }
        mask &= mask - 1;
      }
      s->peaks[d] = pk;
    }
    if (av4 != 15) {
      for (int k = 0; k < 4; k++)
        if (!((av4 >> k) & 1))
          s->peaks[dst + k] = s->totals[dst + k] = INFINITY;
    }
  }
}
#endif
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("default", "avx2", "arch=x86-64-v4")))
#endif
static void pending_costs(Stage *s, int job) {
  Context *c = s->c;
  int b = s->b;
  memset(s->owned, 0, b * sizeof(int64_t));
  memset(s->removed, 0, b * sizeof(int64_t));
#ifdef OPT_PC
  if (s->incoming_sources) {
    if (s->incoming_dst_dirty) {
      if (s->incoming_nnz < b * (b + 1) / 8) {
        uint64_t dirty = s->incoming_dst_dirty;
        while (dirty) {
          int r = __builtin_ctzll(dirty);
          dirty &= dirty - 1;
          uint64_t sources = s->incoming_sources[r];
          while (sources) {
            int src = __builtin_ctzll(sources);
            sources &= sources - 1;
            s->incoming[(size_t)src * b + r] = 0;
          }
          s->incoming_sources[r] = 0;
          s->incoming_totals[r] = 0;
        }
      } else {
        memset(s->incoming, 0, (size_t)b * b * sizeof(int64_t));
        memset(s->incoming_sources, 0, b * sizeof(uint64_t));
        memset(s->incoming_totals, 0, b * sizeof(int64_t));
      }
      s->incoming_dst_dirty = 0;
    }
    if (s->vrow_dirty) {
      memset(s->incoming + (size_t)b * b, 0, b * sizeof(int64_t));
      s->vrow_dirty = 0;
    }
  } else
    memset(s->incoming, 0, (size_t)b * (b + 1) * sizeof(int64_t));
  s->incoming_nnz = 0;
  int64_t ot = 0, rt = 0;
#else
  if (s->incoming_sources && s->incoming_nnz < b * (b + 1) / 8) {
    for (int r = 0; r < b; r++) {
      uint64_t sources = s->incoming_sources[r];
      while (sources) {
        int src = __builtin_ctzll(sources);
        sources &= sources - 1;
        s->incoming[(size_t)src * b + r] = 0;
      }
      s->incoming[(size_t)b * b + r] = 0;
    }
  } else
    memset(s->incoming, 0, (size_t)b * (b + 1) * sizeof(int64_t));
  s->incoming_nnz = 0;
  if (s->incoming_sources) {
    memset(s->incoming_sources, 0, b * sizeof(uint64_t));
    memset(s->incoming_totals, 0, b * sizeof(int64_t));
  }
#endif
  s->pending = 0;
  for (int64_t e = c->ooff[job]; e < c->ooff[job + 1]; e++) {
    int p = c->opieces[e];
    if (!s->active[p])
      continue;
    if (s->present) {
      uint64_t mask = s->present[p];
#ifdef OPT_PC
      if (mask) {
        int64_t plen = c->plen[p];
        ot += (int64_t)__builtin_popcountll(mask) * plen;
        while (mask) {
          int r = __builtin_ctzll(mask);
          s->owned[r] += plen;
          mask &= mask - 1;
        }
      }
#else
      while (mask) {
        int r = __builtin_ctzll(mask);
        s->owned[r] += c->plen[p];
        mask &= mask - 1;
      }
#endif
    } else
      for (int r = 0; r < b; r++)
        if (REF(s, p, r)) {
          s->owned[r] += c->plen[p];
#ifdef OPT_PC
          ot += c->plen[p];
#endif
        }
    if (REF(s, p, b) > self_consumer(c, p, job))
      s->pending += c->plen[p];
  }
  int need_count;
  const int *needs = needed_pieces(c, job, &need_count);
  for (int e = 0; e < need_count; e++) {
    int p = needs[e];
    if (!s->active[p])
      continue;
    int src = s->owner[c->powner[p]];
    if (src != b && REF(s, p, b) == 1) {
      s->removed[src] += c->plen[p];
#ifdef OPT_PC
      rt += c->plen[p];
#endif
    }
    if (s->present) {
      uint64_t mask = s->available & ~s->present[p];
      if (src < b)
        mask &= ~(UINT64_C(1) << src);
      int64_t length = c->plen[p];
      /* Identical source/destination sets share one matrix increment. */
      while (e + 1 < need_count) {
        int next = needs[e + 1];
        if (!s->active[next] || s->owner[c->powner[next]] != src)
          break;
        uint64_t next_mask = s->available & ~s->present[next];
        if (src < b)
          next_mask &= ~(UINT64_C(1) << src);
        if (next_mask != mask)
          break;
        e++;
        length += c->plen[next];
        if (src != b && REF(s, next, b) == 1) {
          s->removed[src] += c->plen[next];
#ifdef OPT_PC
          rt += c->plen[next];
#endif
        }
      }
#if defined(__GNUC__)
      if (mask && src == b && b % 4 == 0) {
#ifdef OPT_PC
        s->vrow_dirty |= mask;
        static const uint64_t pc_sel_lut[16][4] = {
            {0, 0, 0, 0},
            {~UINT64_C(0), 0, 0, 0},
            {0, ~UINT64_C(0), 0, 0},
            {~UINT64_C(0), ~UINT64_C(0), 0, 0},
            {0, 0, ~UINT64_C(0), 0},
            {~UINT64_C(0), 0, ~UINT64_C(0), 0},
            {0, ~UINT64_C(0), ~UINT64_C(0), 0},
            {~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), 0},
            {0, 0, 0, ~UINT64_C(0)},
            {~UINT64_C(0), 0, 0, ~UINT64_C(0)},
            {0, ~UINT64_C(0), 0, ~UINT64_C(0)},
            {~UINT64_C(0), ~UINT64_C(0), 0, ~UINT64_C(0)},
            {0, 0, ~UINT64_C(0), ~UINT64_C(0)},
            {~UINT64_C(0), 0, ~UINT64_C(0), ~UINT64_C(0)},
            {0, ~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0)},
            {~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0)},
        };
#endif
        typedef uint64_t U4 __attribute__((vector_size(32)));
        U4 lengths = {(uint64_t)length, (uint64_t)length, (uint64_t)length,
                      (uint64_t)length};
        int64_t *row = s->incoming + (size_t)src * b;
        for (int dst = 0; dst < b; dst += 4) {
          unsigned bits = (unsigned)(mask >> dst) & 15;
          if (!bits)
            continue;
          U4 select, v;
#ifdef OPT_PC
          memcpy(&select, pc_sel_lut[bits], sizeof(select));
#else
          select = (U4){UINT64_C(0) - (bits & 1),
                        UINT64_C(0) - ((bits >> 1) & 1),
                        UINT64_C(0) - ((bits >> 2) & 1),
                        UINT64_C(0) - ((bits >> 3) & 1)};
#endif
          memcpy(&v, row + dst, sizeof(v));
          v += select & lengths;
          memcpy(row + dst, &v, sizeof(v));
        }
        mask = 0;
      }
#endif
      if (mask && src < b) {
        int64_t *row = s->incoming + (size_t)src * b;
        uint64_t src_bit = UINT64_C(1) << src;
#ifdef OPT_PC
        s->incoming_dst_dirty |= mask;
#endif
        int nnz_add = 0;
        while (mask) {
          int dst = __builtin_ctzll(mask);
          row[dst] += length;
          uint64_t prev = s->incoming_sources[dst];
          nnz_add += !(prev & src_bit);
          s->incoming_sources[dst] = prev | src_bit;
          s->incoming_totals[dst] += length;
          mask &= mask - 1;
        }
        s->incoming_nnz += nnz_add;
      } else {
#ifdef OPT_PC
        if (mask && src == b)
          s->vrow_dirty |= mask;
#endif
        while (mask) {
          int dst = __builtin_ctzll(mask);
          s->incoming[(size_t)src * b + dst] += length;
          mask &= mask - 1;
        }
      }
    } else
      for (int dst = 0; dst < b; dst++)
        if (s->counts[dst] < s->caps[dst] && src != dst && !REF(s, p, dst)) {
          s->incoming[(size_t)src * b + dst] += c->plen[p];
          if (s->incoming_sources && src < b) {
#ifdef OPT_PC
            s->incoming_dst_dirty |= UINT64_C(1) << dst;
#endif
            s->incoming_nnz +=
                !(s->incoming_sources[dst] & (UINT64_C(1) << src));
            s->incoming_sources[dst] |= UINT64_C(1) << src;
            s->incoming_totals[dst] += c->plen[p];
          }
#ifdef OPT_PC
          else if (s->incoming_sources && src == b)
            s->vrow_dirty |= UINT64_C(1) << dst;
#endif
        }
  }
#ifdef OPT_PC
  int64_t send_total = s->send_total;
  int64_t virtual_total = s->virtual_total - rt - ot;
#if defined(__x86_64__) && defined(__GNUC__)
  if (s->incoming_sources) {
    if ((b & 7) == 0 && b >= 8 && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512f")) {
      pending_costs_avx512_finish(s, b, ot, rt, send_total, virtual_total);
      return;
    }
    if ((b & 3) == 0 && b >= 4 && __builtin_cpu_supports("avx2") &&
        (uint64_t)(send_total + s->virtual_total + ot + rt + s->pending) <
            (UINT64_C(1) << 49)) {
      pending_costs_avx2_finish(s, b, ot, rt, send_total, virtual_total);
      return;
    }
  }
#endif
#else
  int64_t ot = 0, rt = 0, send_total = 0, virtual_total = 0;
  for (int r = 0; r < b; r++) {
    ot += s->owned[r];
    rt += s->removed[r];
  }
  for (int r = 0; r <= b; r++) {
    send_total += s->send[r];
    virtual_total += s->vsend[r];
  }
  virtual_total -= rt + ot;
#endif
  /* For r != dst, only add[(size_t)r*b] depends on the candidate. All incoming
   * increments are nonnegative: retain the largest baseline excluding dst,
   * then reevaluate only sending endpoints with a nonzero increment.
   * The destination and virtual bucket are evaluated separately. */
  double largest = -INFINITY, second = -INFINITY;
  int largest_rank = -1;
  if (s->incoming_sources)
    for (int r = 0; r < b; r++) {
      s->base_virtual[r] =
          MAX2(s->vsend[r] - s->removed[r], s->vrecv[r] - s->owned[r]) *
          s->virtual_unit;
      double value = MAX2(s->send[r], s->recv[r] + s->owned[r]) * s->unit +
                     s->base_virtual[r];
      if (value > largest) {
        second = largest;
        largest = value;
        largest_rank = r;
      } else
        second = MAX2(second, value);
    }
  int64_t *vrow = s->incoming + (size_t)b * b;
  double unit = s->unit, vunit = s->virtual_unit;
  int64_t vsend_b_minus_ot = s->vsend[b] - ot;
  int64_t vrecv_b_base = s->vrecv[b] - rt + s->pending;
  int64_t vtot_base = virtual_total + s->pending;
  for (int dst = 0; dst < b; dst++) {
    if (s->counts[dst] >= s->caps[dst]) {
      s->peaks[dst] = s->totals[dst] = INFINITY;
      continue;
    }
    int64_t *add = s->incoming + dst, received = 0;
    if (s->incoming_sources)
      received = s->incoming_totals[dst];
    else
      for (int r = 0; r < b; r++)
        received += add[(size_t)r * b];
    int64_t sent = ot - s->owned[dst];
    int64_t vadd = vrow[dst];
    double peak = MAX2(vsend_b_minus_ot + vadd, vrecv_b_base) * vunit;
    if (s->incoming_sources) {
      peak = MAX2(peak, dst == largest_rank ? second : largest);
      uint64_t mask = s->incoming_sources[dst] & ~(UINT64_C(1) << dst);
      while (mask) {
        int r = __builtin_ctzll(mask);
        int64_t send_r = s->send[r] + add[(size_t)r * b];
        if (send_r > s->recv[r] + s->owned[r]) {
          double value = (double)send_r * unit + s->base_virtual[r];
          peak = MAX2(peak, value);
        }
        mask &= mask - 1;
      }
      double local = MAX2(s->send[dst] + sent, s->recv[dst] + received) * unit +
                     MAX2(s->vsend[dst] - s->removed[dst] + s->pending,
                          s->vrecv[dst] - s->owned[dst] + vadd) *
                         vunit;
      peak = MAX2(peak, local);
    } else {
      for (int r = 0; r < b; r++) {
        int64_t send = s->send[r] + add[(size_t)r * b], recv = s->recv[r];
        int64_t vsend = s->vsend[r] - s->removed[r],
                vrecv = s->vrecv[r] - s->owned[r];
        if (r == dst) {
          send += sent;
          recv += received;
          vsend += s->pending;
          vrecv += vadd;
        } else
          recv += s->owned[r];
        double p = MAX2(send, recv) * unit + MAX2(vsend, vrecv) * vunit;
        peak = MAX2(peak, p);
      }
    }
    s->peaks[dst] = peak;
    s->totals[dst] =
        (send_total + sent + received) * unit + (vtot_base + vadd) * vunit;
  }
}
typedef struct {
  const Pair *base;
  int oldpos, newpos, dst;
} OrderView;
static inline OrderView order_view(Stage *s, const Pair *base, int oldpos,
                                   double value, int dst) {
  if (s->b < 16) {
    Pair key = {value, dst};
    int lo = 0, hi = s->b;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (pair_cmp(&base[mid], &key) < 0)
        lo = mid + 1;
      else
        hi = mid;
    }
    lo -= pair_cmp(&base[oldpos], &key) < 0;
    return (OrderView){base, oldpos, lo, dst};
  }
  Pair key = {value, dst};
  int at = oldpos;
  if (pair_cmp(&key, &base[oldpos]) < 0) {
    while (at > 0 && pair_cmp(&key, &base[at - 1]) < 0)
      at--;
  } else {
    while (at + 1 < s->b && pair_cmp(&base[at + 1], &key) < 0)
      at++;
  }
  return (OrderView){base, oldpos, at, dst};
}
static int order_rank(OrderView v, int k) {
  if (k == v.newpos)
    return v.dst;
  int j = k - (k > v.newpos);
  return v.base[j + (j >= v.oldpos)].id;
}
static inline int can_win(Stage *s, int dst, double lower, double best,
                          int best_dst) {
  if (s->all_scores)
    return 1;
  if (lower < best)
    return 1;
  if (lower > best)
    return 0;
  if (best_dst < 0)
    return 1;
#ifdef OPT_PS64
  double p0 = s->peaks[dst], p1 = s->peaks[best_dst];
  if (p0 != p1)
    return p0 < p1;
  double t0 = s->totals[dst], t1 = s->totals[best_dst];
  if (t0 != t1)
    return t0 < t1;
  double l0 = s->loads[dst], l1 = s->loads[best_dst];
  if (l0 != l1)
    return l0 < l1;
  return dst < best_dst;
#else
  double a[4] = {s->peaks[dst], s->totals[dst], s->loads[dst], dst};
  double b[4] = {s->peaks[best_dst], s->totals[best_dst], s->loads[best_dst],
                 best_dst};
  return lex(a, b, 4) < 0;
#endif
}
static void pending_scores_reference(Stage *s, int job, int ns,
                                     const double *low, const double *high,
                                     int offset) {
  int b = s->b, nc = 0;
  double target = s->target;
  int balanced = 1;
  for (int r = 0; r < b; r++) {
    s->scores[r] = INFINITY;
    s->gaps[r] = s->caps[r] - s->counts[r];
    s->scratchloads[r] = s->loads[r];

    if (!s->gaps[r] && s->loads[r] != target)
      balanced = 0;
  }
  if (target == 0) {
    for (int r = 0; r < b; r++)
      if (s->gaps[r])
        s->scores[r] = 0;
    return;
  }
  /* Complete scoring does not need a candidate traversal order. */
  if (!s->all_scores) {
    for (int i = 0; i < b; i++) {
      int r = s->choices[i].id;
      s->choices[i] =
          (Choice){{s->gaps[r] ? s->peaks[r] : INFINITY,
                    s->gaps[r] ? s->totals[r] : INFINITY, s->loads[r]},
                   s->counts[r],
                   r};
    }
    for (int i = 1; i < b; i++) {
      Choice key = s->choices[i];
      int j = i;
      while (j && choice_cmp(&key, &s->choices[j - 1]) < 0) {
        s->choices[j] = s->choices[j - 1];
        j--;
      }
      s->choices[j] = key;
    }
  }
  /* With conserved slots/work, descending prefixes complement ascending ones.
   * Single-block supply is globally sorted; whole-group scoring keeps both. */
  if (s->dirty_order == -2) {
    for (int i = 0; i < b; i++) {
      int r = s->asc[i].id;
      s->asc[i].v = density(target, s->loads[r], s->gaps[r]);
    }
    pair_insertion_sort(s->asc, b);
    for (int i = 0; i < b; i++) {
      s->apos[s->asc[i].id] = i;
    }
  } else if (s->dirty_order >= 0) {
    int r = s->dirty_order;
    double value = density(target, s->loads[r], s->gaps[r]);
    Pair *order = s->asc;
    int *positions = s->apos;
    Pair key = {value, r};
    int oldpos = positions[r], lo = 0, hi = b;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (pair_cmp(&order[mid], &key) < 0)
        lo = mid + 1;
      else
        hi = mid;
    }
    int at = lo - (pair_cmp(&order[oldpos], &key) < 0);
    if (at < oldpos)
      memmove(order + at + 1, order + at, (oldpos - at) * sizeof(Pair));
    else if (at > oldpos)
      memmove(order + oldpos, order + oldpos + 1, (at - oldpos) * sizeof(Pair));
    order[at] = key;
    for (int k = MIN2(at, oldpos); k <= MAX2(at, oldpos); k++)
      positions[order[k].id] = k;
  }
  s->dirty_order = -1;
  int first_bad = b;
  {
    s->prefix_counts[0] = 0;
    s->prefix_loads[0] = 0;
    for (int k = 0; k < b; k++) {
      int r = s->asc[k].id;
      s->prefix_counts[k + 1] = s->prefix_counts[k] + s->gaps[r];
      s->prefix_loads[k + 1] = s->prefix_loads[k] + s->loads[r];
      if (k < b - 1 && first_bad == b &&
          s->prefix_loads[k + 1] + low[MIN2(s->prefix_counts[k + 1], ns)] >
              (k + 1) * target)
        first_bad = k;
    }
  }
  double largest = -INFINITY, second = 0;
  int largest_rank = 0, have_independent = 0;
  double best = INFINITY;
  int best_dst = -1;
  for (nc = 0; nc < b; nc++) {
    int dst = s->choices[nc].id;
    if (!s->gaps[dst])
      continue;
    double minimum = s->group_size > 1 ? packing_ratio(s, dst, &job, 1) : 0;
    minimum = minimum <= 1 + TOL ? 0 : (minimum - 1) * (target / s->group_size);
    if (!can_win(s, dst, minimum, best, best_dst))
      continue;
    int oldgap = s->gaps[dst], gap = oldgap - 1;
    double oldload = s->scratchloads[dst], load = oldload + s->c->w[job];
    s->gaps[dst] = gap;
    s->scratchloads[dst] = load;
    double value = density(target, load, gap);
    int feasible = minimum <= 0 && balanced && (gap > 0 || load == target);
    if (feasible) {
      OrderView view = order_view(s, s->asc, s->apos[dst], value, dst);
      int start = MIN2(view.oldpos, view.newpos);
      int needed = s->prefix_counts[start];
      double current = s->prefix_loads[start];
      if (first_bad < start)
        feasible = 0;
      for (int k = start; feasible && k < b - 1; k++) {
        int r = order_rank(view, k);
        needed += s->gaps[r];
        current += s->scratchloads[r];
        if (current + low[needed] > (k + 1) * target) {
          feasible = 0;
          break;
        }
      }
    }
    if (feasible)
      s->scores[dst] = 0;
    else {
      if (!have_independent) {
        for (int r = 0; r < b; r++) {
          s->independent[r] = bound(s->caps[r] - s->counts[r], s->loads[r],
                                    target, ns, low, high, offset);
          if (s->independent[r] > largest) {
            largest = s->independent[r];
            largest_rank = r;
          }
        }
        for (int r = 0; r < b; r++)
          if (r != largest_rank)
            second = MAX2(second, s->independent[r]);
        {
          s->prefix_bounds[0] = 0;
          for (int k = 0; k < b; k++) {
            double value = s->prefix_bounds[k];
            if (k > 0 && k < b - 1)
              value = MAX2(
                  value, bound(s->prefix_counts[k + 1], s->prefix_loads[k + 1],
                               (k + 1) * target, ns, low, high, offset));
            s->prefix_bounds[k + 1] = value;
          }
          /* Beyond both insertion positions every candidate changes the
           * same prefix by one slot and the current block's workload. */
          s->suffix_bounds[b] = 0;
          for (int k = b - 1; k >= 2; k--) {
            int count = s->prefix_counts[k] - 1;
            double value = s->suffix_bounds[k + 1];
            if (count >= 0)
              value =
                  MAX2(value, bound(count, s->prefix_loads[k] + s->c->w[job],
                                    k * target, ns, low, high, offset));
            s->suffix_bounds[k] = value;
          }
          s->suffix_bounds[1] = b > 1 ? s->suffix_bounds[2] : 0;
        }
        have_independent = 1;
      }
      double answer = MAX2(minimum, dst == largest_rank ? second : largest);
      answer = MAX2(answer, bound(gap, load, target, ns, low, high, offset));
      {
        int oldpos = s->apos[dst];
        /* One side of the moved interval is known before the insertion search.
         */
        answer = MAX2(answer, value <= s->asc[oldpos].v
                                  ? s->suffix_bounds[oldpos + 1]
                                  : s->prefix_bounds[oldpos]);
      }
      if (can_win(s, dst, answer, best, best_dst)) {
        OrderView view = order_view(s, s->asc, s->apos[dst], value, dst);
        int start = MIN2(view.oldpos, view.newpos);
        int needed = s->prefix_counts[start];
        double current = s->prefix_loads[start];
        answer = MAX2(answer, s->prefix_bounds[start]);
        int end = MAX2(view.oldpos, view.newpos);
        answer = MAX2(answer, s->suffix_bounds[end + 1]);
        for (int k = start; can_win(s, dst, answer, best, best_dst) && k < end;
             k++) {
          int r = order_rank(view, k);
          needed += s->gaps[r];
          current += s->scratchloads[r];
          if (k > 0) {
            answer = MAX2(answer, bound(needed, current, (k + 1) * target, ns,
                                        low, high, offset));
            if (!can_win(s, dst, answer, best, best_dst))
              break;
          }
        }
        if (can_win(s, dst, answer, best, best_dst))
          s->scores[dst] = answer;
      }
    }
    s->gaps[dst] = oldgap;
    s->scratchloads[dst] = oldload;
    if (!s->all_scores && s->scores[dst] <= 0)
      break;
    if (isfinite(s->scores[dst]) &&
        can_win(s, dst, s->scores[dst], best, best_dst)) {
      best = s->scores[dst];
      best_dst = dst;
    }
  }
}
static double lower_bound(int count, double load, double goal, int ns,
                          const double *low, const double *high, int offset) {
  (void)high;
  (void)offset;
  double value = load + low[MIN2(count, ns)] - goal;
  return MAX2(0, value);
}
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("default", "avx2", "arch=x86-64-v4")))
#endif
static double shared_prefix_bounds(Stage *s, int ns, const double *low,
                                   double work) {
  int b = s->b, pivot = 0;
  double target = s->target;
  s->prefix_bounds[0] = 0;
#if defined(OPT_PS64) && defined(__GNUC__)
  typedef double V4 __attribute__((vector_size(32)));
  int kp = 1;
  double pbest = 0;
  for (; kp + 3 < b; kp += 4) {
    int c0 = s->prefix_counts[kp], c1 = s->prefix_counts[kp + 1],
        c2 = s->prefix_counts[kp + 2], c3 = s->prefix_counts[kp + 3];
    if (c0 <= s->supply_cutoff)
      pivot = kp;
    if (c1 <= s->supply_cutoff)
      pivot = kp + 1;
    if (c2 <= s->supply_cutoff)
      pivot = kp + 2;
    if (c3 <= s->supply_cutoff)
      pivot = kp + 3;
    V4 loads;
    memcpy(&loads, s->prefix_loads + kp, sizeof(loads));
    V4 supply = {low[MIN2(c0, ns)], low[MIN2(c1, ns)], low[MIN2(c2, ns)],
                 low[MIN2(c3, ns)]};
    V4 sizes = {(double)kp, (double)(kp + 1), (double)(kp + 2),
                (double)(kp + 3)};
    V4 v = loads + supply - sizes * target;
    pbest = MAX2(pbest, v[0]);
    s->prefix_bounds[kp] = pbest;
    pbest = MAX2(pbest, v[1]);
    s->prefix_bounds[kp + 1] = pbest;
    pbest = MAX2(pbest, v[2]);
    s->prefix_bounds[kp + 2] = pbest;
    pbest = MAX2(pbest, v[3]);
    s->prefix_bounds[kp + 3] = pbest;
  }
  for (; kp < b; kp++) {
    int count = s->prefix_counts[kp];
    if (count <= s->supply_cutoff)
      pivot = kp;
    pbest = MAX2(pbest, s->prefix_loads[kp] + low[MIN2(count, ns)] -
                            kp * target);
    s->prefix_bounds[kp] = pbest;
  }
#else
  for (int k = 1; k < b; k++) {
    int count = s->prefix_counts[k];
    if (count <= s->supply_cutoff)
      pivot = k;
    s->prefix_bounds[k] =
        MAX2(s->prefix_bounds[k - 1],
             s->prefix_loads[k] + low[MIN2(count, ns)] - k * target);
  }
#endif
  s->prefix_bounds[b] = s->prefix_bounds[b - 1];
  s->suffix_bounds[b] = 0;
  int k = b - 1;
#if defined(__GNUC__)
#ifndef OPT_PS64
  typedef double V4 __attribute__((vector_size(32)));
#endif
  for (; k >= 4; k -= 4) {
    int c0 = s->prefix_counts[k] - 1, c1 = s->prefix_counts[k - 1] - 1,
        c2 = s->prefix_counts[k - 2] - 1, c3 = s->prefix_counts[k - 3] - 1;
    V4 loads = {s->prefix_loads[k], s->prefix_loads[k - 1],
                s->prefix_loads[k - 2], s->prefix_loads[k - 3]};
    V4 supply = {low[MAX2(0, MIN2(c0, ns))], low[MAX2(0, MIN2(c1, ns))],
                 low[MAX2(0, MIN2(c2, ns))], low[MAX2(0, MIN2(c3, ns))]};
    V4 sizes = {(double)k, (double)(k - 1), (double)(k - 2), (double)(k - 3)};
    V4 v = (loads + work) + supply - sizes * target;
    double best = s->suffix_bounds[k + 1];
    if (c0 >= 0)
      best = MAX2(best, v[0]);
    s->suffix_bounds[k] = best;
    if (c1 >= 0)
      best = MAX2(best, v[1]);
    s->suffix_bounds[k - 1] = best;
    if (c2 >= 0)
      best = MAX2(best, v[2]);
    s->suffix_bounds[k - 2] = best;
    if (c3 >= 0)
      best = MAX2(best, v[3]);
    s->suffix_bounds[k - 3] = best;
  }
#endif
  for (; k >= 1; k--) {
    int count = s->prefix_counts[k] - 1;
    double best = s->suffix_bounds[k + 1];
    if (count >= 0)
      best = MAX2(best, s->prefix_loads[k] + work + low[MIN2(count, ns)] -
                            k * target);
    s->suffix_bounds[k] = best;
  }
  return MAX2(s->prefix_bounds[pivot], s->suffix_bounds[pivot + 1]);
}
static inline int stage_choice_key(Stage *s, int x, int y) {
  if (s->peaks[x] < s->peaks[y])
    return -1;
  if (s->peaks[x] > s->peaks[y])
    return 1;
  if (s->totals[x] < s->totals[y])
    return -1;
  if (s->totals[x] > s->totals[y])
    return 1;
  if (s->loads[x] < s->loads[y])
    return -1;
  if (s->loads[x] > s->loads[y])
    return 1;
  return 0;
}
#if defined(OPT_PS8) && defined(__x86_64__) && defined(__GNUC__)
static __attribute__((target("avx2"))) int
pending_scores_b8_avx2(Stage *s, int job, int ns, const double *low) {
  double target = s->target, work = s->c->w[job], best_score = INFINITY;
  int counts[9] = {0};
  double loads[9] = {0}, before[9] = {0}, after[9] = {0};
  double goals[9], asc_v[8];
  int asc_id[8];
  for (int k = 0; k < 8; k++) {
    int r = s->asc[k].id;
    asc_v[k] = s->asc[k].v;
    asc_id[k] = r;
    goals[k + 1] = (k + 1) * target;
    counts[k + 1] = counts[k] + s->gaps[r];
    loads[k + 1] = loads[k] + s->loads[r];
    before[k + 1] = before[k];
    if (k < 7) {
      int c1 = counts[k + 1] < ns ? counts[k + 1] : ns;
      double v = loads[k + 1] + low[c1] - goals[k + 1];
      if (v > before[k + 1])
        before[k + 1] = v;
    }
  }
  for (int k = 7; k > 0; k--) {
    double a = after[k + 1];
    if (counts[k]) {
      int c1 = counts[k] - 1;
      if (c1 > ns)
        c1 = ns;
      double v = loads[k] + work + low[c1] - goals[k];
      if (v > a)
        a = v;
    }
    after[k] = a;
  }
  __m256d a0 = _mm256_loadu_pd(asc_v);
  __m256d a1 = _mm256_loadu_pd(asc_v + 4);
  double tol_lim = 8 * target * TOL;
  for (int dst = 0; dst < 8; dst++) {
    int gdst = s->gaps[dst];
    if (!gdst)
      continue;
    int oldpos = s->apos[dst];
    double score = MAX2(before[oldpos], after[oldpos + 1]);
    if (score <= best_score) {
      int gap = gdst - 1;
      double ldst = s->loads[dst];
      double load = ldst + work;
      double value = density(target, load, gap);
      __m256d vv = _mm256_set1_pd(value);
      unsigned lt =
          (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(a0, vv, _CMP_LT_OQ)) |
          ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(a1, vv, _CMP_LT_OQ))
           << 4);
      unsigned eq =
          (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(a0, vv, _CMP_EQ_OQ)) |
          ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(a1, vv, _CMP_EQ_OQ))
           << 4);
      int newpos = __builtin_popcount(lt) - ((lt >> oldpos) & 1);
      while (eq) {
        int k = __builtin_ctz(eq);
        eq &= eq - 1;
        newpos += (asc_id[k] < dst);
      }
      int start = MIN2(oldpos, newpos), end = MAX2(oldpos, newpos);
      score = MAX2(before[start], after[end + 1]);
      if (newpos < oldpos) {
        for (int k = start; k < end && score <= best_score; k++) {
          int c1 = counts[k] + gap;
          if (c1 > ns)
            c1 = ns;
          double v = loads[k] + load + low[c1] - goals[k + 1];
          if (v > score)
            score = v;
        }
      } else {
        for (int k = start; k < end && score <= best_score; k++) {
          int c1 = counts[k + 2] - gdst;
          if (c1 > ns)
            c1 = ns;
          double v = loads[k + 2] - ldst + low[c1] - goals[k + 1];
          if (v > score)
            score = v;
        }
      }
    }
    s->scores[dst] = score;
    if (score < best_score)
      best_score = score;
    if (score > 0 && score <= tol_lim)
      return 1;
  }
  return 0;
}
#endif
static void pending_scores(Stage *s, int job, int ns, const double *low,
                           const double *high, int offset) {
  s->fast_winner = -1;
  if (!s->exact_work) {
    pending_scores_reference(s, job, ns, low, high, offset);
    return;
  }
  int b = s->b, nc = 0;
  int changed = s->dirty_order;
  int cached = s->prefix_valid && changed >= 0;
  int oldpos = cached ? s->apos[changed] : 0;
  double oldload =
      cached ? s->prefix_loads[oldpos + 1] - s->prefix_loads[oldpos] : 0;
  int oldgap =
      cached ? s->prefix_counts[oldpos + 1] - s->prefix_counts[oldpos] : 0;
  double target = s->target;
  int balanced = !s->full_bad;
  double maximum_load = s->maximum_load;
  for (int r = 0; r < b; r++)
    s->scores[r] = INFINITY;
  if (s->demand_refresh || changed == -2) {
    for (int r = 0; r < b; r++) {
      s->gaps[r] = s->caps[r] - s->counts[r];
      s->scratchloads[r] = s->loads[r];
    }
    s->demand_refresh = 0;
  } else if (changed >= 0) {
    s->gaps[changed] = s->caps[changed] - s->counts[changed];
    s->scratchloads[changed] = s->loads[changed];
  }
  if (target == 0) {
    for (int r = 0; r < b; r++)
      if (s->gaps[r])
        s->scores[r] = 0;
    return;
  }
  /* Separate representable density values by more than division roundoff.
   * Together with exact integer prefixes, this makes the subset lower bounds
   * conservative even when bucket capacities differ. */
  double magnitude = MAX2(target, maximum_load + s->c->w[job] - target);
  if ((long double)magnitude * b * s->capacity >= 0x1p50L) {
    pending_scores_reference(s, job, ns, low, high, offset);
    s->prefix_valid = 0;
    return;
  }
  /* Only candidate IDs move; scores remain in their bucket arrays. */
  if (!s->all_scores) {
#ifdef OPT_PS64
    int *cids = s->choice_ids;
    const double *peaks = s->peaks, *totals = s->totals, *loads = s->loads;
    const int *counts = s->counts, *gaps = s->gaps;
    for (int i = 1; i < b; i++) {
      int key = cids[i];
      if (!gaps[key])
        continue;
      double kp = peaks[key], kt = totals[key], kl = loads[key];
      int kc = counts[key];
      int j = i;
      while (j) {
        int prev = cids[j - 1];
        double pp = peaks[prev];
        if (kp > pp)
          break;
        if (kp == pp) {
          double pt = totals[prev];
          if (kt > pt)
            break;
          if (kt == pt) {
            double pl = loads[prev];
            if (kl > pl)
              break;
            if (kl == pl) {
              int pc = counts[prev];
              if (kc > pc || (kc == pc && key >= prev))
                break;
            }
          }
        }
        cids[j] = prev;
        j--;
      }
      cids[j] = key;
    }
#else
    for (int i = 1; i < b; i++) {
      int key = s->choices[i].id, j = i;
      while (j) {
        int previous = s->choices[j - 1].id,
            cmp = stage_choice_key(s, key, previous);
        if (cmp > 0 || (!cmp && (s->counts[key] > s->counts[previous] ||
                                 (s->counts[key] == s->counts[previous] &&
                                  key >= previous))))
          break;
        s->choices[j].id = previous;
        j--;
      }
      s->choices[j].id = key;
    }
#endif
  }
  /* With conserved slots/work, descending prefixes complement ascending ones.
   * Single-block supply is globally sorted; whole-group scoring keeps both. */
  if (s->dirty_order == -2) {
    for (int i = 0; i < b; i++) {
      int r = s->asc[i].id;
      s->asc[i].v = density(target, s->loads[r], s->gaps[r]);
    }
    pair_insertion_sort(s->asc, b);
    for (int i = 0; i < b; i++) {
      s->apos[s->asc[i].id] = i;
    }
  } else if (s->dirty_order >= 0) {
    int r = s->dirty_order;
    double value = density(target, s->loads[r], s->gaps[r]);
    Pair *order = s->asc;
    int *positions = s->apos;
    Pair key = {value, r};
    int oldpos = positions[r];
#ifdef OPT_PS8
    if (b <= 8) {
      int at = oldpos;
      if (pair_cmp(&key, &order[oldpos]) < 0) {
        while (at > 0 && pair_cmp(&key, &order[at - 1]) < 0) {
          order[at] = order[at - 1];
          positions[order[at].id] = at;
          at--;
        }
      } else {
        while (at + 1 < b && pair_cmp(&order[at + 1], &key) < 0) {
          order[at] = order[at + 1];
          positions[order[at].id] = at;
          at++;
        }
      }
      order[at] = key;
      positions[r] = at;
    } else
#endif
    {
      int lo = 0, hi = b;
      while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (pair_cmp(&order[mid], &key) < 0)
          lo = mid + 1;
        else
          hi = mid;
      }
      int at = lo - (pair_cmp(&order[oldpos], &key) < 0);
      if (at < oldpos)
        memmove(order + at + 1, order + at, (oldpos - at) * sizeof(Pair));
      else if (at > oldpos)
        memmove(order + oldpos, order + oldpos + 1, (at - oldpos) * sizeof(Pair));
      order[at] = key;
      for (int k = MIN2(at, oldpos); k <= MAX2(at, oldpos); k++)
        positions[order[k].id] = k;
    }
  }
  s->dirty_order = -1;
  if (s->all_scores && b <= 8 && s->group_size <= 1) {
    s->prefix_valid = 0;
#if defined(OPT_PS8) && defined(__x86_64__) && defined(__GNUC__)
    if (b == 8 && __builtin_cpu_supports("avx2")) {
      if (pending_scores_b8_avx2(s, job, ns, low))
        pending_scores_reference(s, job, ns, low, high, offset);
      return;
    }
#endif
    double work = s->c->w[job], best_score = INFINITY;
    int counts[9] = {0};
    double loads[9] = {0}, before[9] = {0}, after[9] = {0};
#ifdef OPT_PS8
    double goals[9];
    double asc_v[8];
    int asc_id[8];
    for (int k = 0; k < b; k++) {
      int r = s->asc[k].id;
      asc_v[k] = s->asc[k].v;
      asc_id[k] = r;
      goals[k + 1] = (k + 1) * target;
      counts[k + 1] = counts[k] + s->gaps[r];
      loads[k + 1] = loads[k] + s->loads[r];
      before[k + 1] = before[k];
      if (k < b - 1) {
        int c1 = counts[k + 1] < ns ? counts[k + 1] : ns;
        double v = loads[k + 1] + low[c1] - goals[k + 1];
        if (v > before[k + 1])
          before[k + 1] = v;
      }
    }
    for (int k = b - 1; k > 0; k--) {
      double a = after[k + 1];
      if (counts[k]) {
        int c1 = counts[k] - 1;
        if (c1 > ns)
          c1 = ns;
        double v = loads[k] + work + low[c1] - goals[k];
        if (v > a)
          a = v;
      }
      after[k] = a;
    }
    for (int dst = 0; dst < b; dst++) {
      int gdst = s->gaps[dst];
      if (!gdst)
        continue;
      int oldpos = s->apos[dst];
      double score = MAX2(before[oldpos], after[oldpos + 1]);
      if (score <= best_score) {
        int gap = gdst - 1;
        double ldst = s->loads[dst];
        double load = ldst + work;
        double value = density(target, load, gap);
        int newpos = 0;
        for (int k = 0; k < b; k++) {
          double bv = asc_v[k];
          newpos += (bv < value) || (bv == value && asc_id[k] < dst);
        }
        newpos -= (asc_v[oldpos] < value);
        int start = MIN2(oldpos, newpos), end = MAX2(oldpos, newpos);
        score = MAX2(before[start], after[end + 1]);
        if (newpos < oldpos) {
          for (int k = start; k < end && score <= best_score; k++) {
            int c1 = counts[k] + gap;
            if (c1 > ns)
              c1 = ns;
            double v = loads[k] + load + low[c1] - goals[k + 1];
            if (v > score)
              score = v;
          }
        } else {
          for (int k = start; k < end && score <= best_score; k++) {
            int c1 = counts[k + 2] - gdst;
            if (c1 > ns)
              c1 = ns;
            double v = loads[k + 2] - ldst + low[c1] - goals[k + 1];
            if (v > score)
              score = v;
          }
        }
      }
      s->scores[dst] = score;
      if (score < best_score)
        best_score = score;
      if (score > 0 && score <= b * target * TOL) {
        pending_scores_reference(s, job, ns, low, high, offset);
        return;
      }
    }
#else
    for (int k = 0; k < b; k++) {
      int r = s->asc[k].id;
      counts[k + 1] = counts[k] + s->gaps[r];
      loads[k + 1] = loads[k] + s->loads[r];
      before[k + 1] = before[k];
      if (k < b - 1)
        before[k + 1] = MAX2(before[k], lower_bound(counts[k + 1], loads[k + 1],
                                                    (k + 1) * target, ns, low,
                                                    high, offset));
    }
    for (int k = b - 1; k > 0; k--) {
      after[k] = after[k + 1];
      if (counts[k])
        after[k] =
            MAX2(after[k], lower_bound(counts[k] - 1, loads[k] + work,
                                       k * target, ns, low, high, offset));
    }
    for (int dst = 0; dst < b; dst++) {
      if (!s->gaps[dst])
        continue;
      int oldpos = s->apos[dst];
      double score = MAX2(before[oldpos], after[oldpos + 1]);
      if (score <= best_score) {
        int gap = s->gaps[dst] - 1;
        double load = s->loads[dst] + work;
        double value = density(target, load, gap);
        int newpos = 0;
        for (int k = 0; k < b; k++) {
          if (k == oldpos)
            continue;
          double bv = s->asc[k].v;
          newpos += (bv < value) || (bv == value && s->asc[k].id < dst);
        }
        int start = MIN2(oldpos, newpos), end = MAX2(oldpos, newpos);
        score = MAX2(before[start], after[end + 1]);
        if (newpos < oldpos) {
          for (int k = start; k < end && score <= best_score; k++)
            score = MAX2(score,
                         lower_bound(counts[k] + gap, loads[k] + load,
                                     (k + 1) * target, ns, low, high, offset));
        } else {
          for (int k = start; k < end && score <= best_score; k++)
            score = MAX2(score,
                         lower_bound(counts[k + 2] - s->gaps[dst],
                                     loads[k + 2] - s->loads[dst],
                                     (k + 1) * target, ns, low, high, offset));
        }
      }
      s->scores[dst] = score;
      best_score = MIN2(best_score, score);
      if (score > 0 && score <= b * target * TOL) {
        pending_scores_reference(s, job, ns, low, high, offset);
        return;
      }
    }
#endif
    return;
  }

  int first_bad = b;
  if (b < 16) {

    {
      s->prefix_counts[0] = 0;
      s->prefix_loads[0] = 0;
      for (int k = 0; k < b; k++) {
        int r = s->asc[k].id;
        s->prefix_counts[k + 1] = s->prefix_counts[k] + s->gaps[r];
        s->prefix_loads[k + 1] = s->prefix_loads[k] + s->loads[r];
        if (k < b - 1 && first_bad == b &&
            s->prefix_loads[k + 1] + low[MIN2(s->prefix_counts[k + 1], ns)] >
                (k + 1) * target)
          first_bad = k;
      }
    }
  } else {
    if (cached) {
      int at = s->apos[changed];
      if (at < oldpos) {
        for (int k = oldpos; k > at; k--) {
          s->prefix_counts[k] = s->prefix_counts[k - 1] + s->gaps[changed];
          s->prefix_loads[k] = s->prefix_loads[k - 1] + s->loads[changed];
        }
      } else {
        for (int k = oldpos + 1; k <= at; k++) {
          s->prefix_counts[k] = s->prefix_counts[k + 1] - oldgap;
          s->prefix_loads[k] = s->prefix_loads[k + 1] - oldload;
        }
      }
      double load_delta = s->loads[changed] - oldload;
      int gap_delta = s->gaps[changed] - oldgap;
      for (int k = MAX2(oldpos, at) + 1; k <= b; k++) {
        s->prefix_counts[k] += gap_delta;
        s->prefix_loads[k] += load_delta;
      }
    } else {
      s->prefix_counts[0] = 0;
      s->prefix_loads[0] = 0;
      for (int k = 0; k < b; k++) {
        int r = s->asc[k].id;
        s->prefix_counts[k + 1] = s->prefix_counts[k] + s->gaps[r];
        s->prefix_loads[k + 1] = s->prefix_loads[k] + s->loads[r];
      }
    }
    s->prefix_valid = 1;
    first_bad = b;
    for (int k = 0; k < b - 1; k++) {
      if (s->prefix_loads[k + 1] + low[MIN2(s->prefix_counts[k + 1], ns)] >
          (k + 1) * target) {
        first_bad = k;
        break;
      }
    }
  }
  /* Sorted demand prefixes dominate individual buckets. With conserved
   * integer work, each upper-bound violation is a complementary lower one.
   * Near the tolerance boundary the reference path preserves its scaling. */
  int have_independent = 0;
  double best = INFINITY, universal = 0;
  int best_dst = -1;
#ifdef OPT_PS64
  double job_work = s->c->w[job];
  double rank_target = s->group_size > 1 ? target / s->group_size : 0;
  int fast_pack_ok = s->group_size > 1 && s->packing_max <= rank_target;
  const int *pc = s->prefix_counts;
  const double *pl = s->prefix_loads;
  const double *pb = s->prefix_bounds;
  const double *sb = s->suffix_bounds;
#endif
  for (nc = 0; nc < b; nc++) {
#ifdef OPT_PS64
    int dst = s->all_scores ? s->choices[nc].id : s->choice_ids[nc];
    if (!s->gaps[dst]) {
      if (!s->all_scores)
        break;
      continue;
    }
#else
    int dst = s->choices[nc].id;
    if (!s->gaps[dst])
      continue;
#endif
    double cutoff = s->all_scores ? INFINITY : best;
    if (isfinite(cutoff) && can_win(s, dst, best, best, best_dst)) {
      uint64_t bits;
      memcpy(&bits, &cutoff, sizeof(bits));
      bits++;
      memcpy(&cutoff, &bits, sizeof(cutoff));
    }
#ifdef OPT_PS64
    int p_old = s->apos[dst];
    if (have_independent) {
      double floor = MAX2(pb[p_old], sb[p_old + 1]);
      if (!(floor < cutoff))
        continue;
    }
    double minimum = 0;
    if (s->group_size > 1 && !(fast_pack_ok && job_work <= s->limits[dst])) {
      minimum = packing_ratio(s, dst, &job, 1);
      minimum = minimum <= 1 + TOL ? 0 : (minimum - 1) * rank_target;
    }
    if (!(minimum < cutoff))
      continue;
    int oldgap = s->gaps[dst], gap = oldgap - 1;
    double oldload = s->loads[dst], load = oldload + job_work;
    double value = density(target, load, gap);
    int feasible = minimum <= 0 && balanced && (gap > 0 || load == target);
    if (feasible) {
      OrderView view = order_view(s, s->asc, p_old, value, dst);
      int start = MIN2(view.oldpos, view.newpos);
      int end = MAX2(view.oldpos, view.newpos);
      if (first_bad < start)
        feasible = 0;
      else if (view.newpos < view.oldpos) {
        for (int k = start; k < end; k++) {
          if (pl[k] + load + low[pc[k] + gap] > (k + 1) * target) {
            feasible = 0;
            break;
          }
        }
      } else {
        for (int k = start; k < end; k++) {
          if (pl[k + 2] - oldload + low[pc[k + 2] - oldgap] >
              (k + 1) * target) {
            feasible = 0;
            break;
          }
        }
      }
      if (feasible) {
        for (int k = end; k < b - 1; k++) {
          if (pl[k + 1] + job_work + low[pc[k + 1] - 1] > (k + 1) * target) {
            feasible = 0;
            break;
          }
        }
      }
    }
    if (feasible)
      s->scores[dst] = 0;
    else {
      if (!have_independent) {
        universal = shared_prefix_bounds(s, ns, low, job_work);
        if (universal <= b * target * TOL)
          universal = 0;
        if (s->group_size > 1) {
          double ratio = s->packing_max / rank_target;
          if (ratio > 1 + TOL)
            universal = MAX2(universal, (ratio - 1) * rank_target);
        }
        have_independent = 1;
      }
      double answer = MAX2(minimum, MAX2(sb[p_old + 1], pb[p_old]));
      if (answer < cutoff) {
        OrderView view = order_view(s, s->asc, p_old, value, dst);
        int start = MIN2(view.oldpos, view.newpos);
        answer = MAX2(answer, pb[start]);
        int end = MAX2(view.oldpos, view.newpos);
        answer = MAX2(answer, sb[end + 1]);
        if (view.newpos < view.oldpos) {
          for (int k = start; k < end && answer < cutoff; k++) {
            int count = pc[k] + gap;
            int c1 = count < ns ? count : ns;
            double v = pl[k] + load + low[c1] - (k + 1) * target;
            if (v > answer)
              answer = v;
          }
        } else {
          for (int k = start; k < end && answer < cutoff; k++) {
            int count = pc[k + 2] - oldgap;
            int c1 = count < ns ? count : ns;
            double v = pl[k + 2] - oldload + low[c1] - (k + 1) * target;
            if (v > answer)
              answer = v;
          }
        }
        if (answer < cutoff)
          s->scores[dst] = answer;
      }
    }
#else
    if (have_independent) {
      int p = s->apos[dst];
      double floor = MAX2(s->prefix_bounds[p], s->suffix_bounds[p + 1]);
      if (!(floor < cutoff))
        continue;
    }
    double minimum = s->group_size > 1 ? packing_ratio(s, dst, &job, 1) : 0;
    minimum = minimum <= 1 + TOL ? 0 : (minimum - 1) * (target / s->group_size);
    if (!(minimum < cutoff))
      continue;
    int oldgap = s->gaps[dst], gap = oldgap - 1;
    double oldload = s->scratchloads[dst], load = oldload + s->c->w[job];
    s->gaps[dst] = gap;
    s->scratchloads[dst] = load;
    double value = density(target, load, gap);
    int feasible = minimum <= 0 && balanced && (gap > 0 || load == target);
    if (feasible) {
      OrderView view = order_view(s, s->asc, s->apos[dst], value, dst);
      int start = MIN2(view.oldpos, view.newpos);
      int needed = s->prefix_counts[start];
      double current = s->prefix_loads[start];
      if (first_bad < start)
        feasible = 0;
      for (int k = start; feasible && k < b - 1; k++) {
        int r = order_rank(view, k);
        needed += s->gaps[r];
        current += s->scratchloads[r];
        if (current + low[needed] > (k + 1) * target) {
          feasible = 0;
          break;
        }
      }
    }
    if (feasible)
      s->scores[dst] = 0;
    else {
      if (!have_independent) {
        universal = shared_prefix_bounds(s, ns, low, s->c->w[job]);
        if (universal <= b * target * TOL)
          universal = 0;
        if (s->group_size > 1) {
          double rank_target = target / s->group_size,
                 ratio = s->packing_max / rank_target;
          if (ratio > 1 + TOL)
            universal = MAX2(universal, (ratio - 1) * rank_target);
        }
        have_independent = 1;
      }
      double answer = minimum;

      {
        int oldpos = s->apos[dst];
        /* One side of the moved interval is known before the insertion search.
         */
        answer = MAX2(answer, MAX2(s->suffix_bounds[oldpos + 1],
                                   s->prefix_bounds[oldpos]));
      }
      if ((answer < cutoff)) {
        OrderView view = order_view(s, s->asc, s->apos[dst], value, dst);
        int start = MIN2(view.oldpos, view.newpos);
        answer = MAX2(answer, s->prefix_bounds[start]);
        int end = MAX2(view.oldpos, view.newpos);
        answer = MAX2(answer, s->suffix_bounds[end + 1]);
        if (view.newpos < view.oldpos) {
          for (int k = start; k < end && answer < cutoff; k++) {
            int count = s->prefix_counts[k] + gap;
            double sum = s->prefix_loads[k] + load;
            answer = MAX2(answer, lower_bound(count, sum, (k + 1) * target, ns,
                                              low, high, offset));
          }
        } else {
          for (int k = start; k < end && answer < cutoff; k++) {
            int count = s->prefix_counts[k + 2] - oldgap;
            double sum = s->prefix_loads[k + 2] - oldload;
            answer = MAX2(answer, lower_bound(count, sum, (k + 1) * target, ns,
                                              low, high, offset));
          }
        }
        if ((answer < cutoff))
          s->scores[dst] = answer;
      }
    }
    s->gaps[dst] = oldgap;
    s->scratchloads[dst] = oldload;
#endif
    if (s->scores[dst] > 0 && s->scores[dst] <= b * target * TOL) {
      pending_scores_reference(s, job, ns, low, high, offset);
      return;
    }
    if (!s->all_scores && s->scores[dst] <= 0) {
      s->fast_winner = dst;
      break;
    }
    if (isfinite(s->scores[dst]) &&
        can_win(s, dst, s->scores[dst], best, best_dst)) {
      best = s->scores[dst];
      best_dst = dst;
    }
    if (!s->all_scores && have_independent && best == universal &&
        (nc + 1 == b || !s->gaps[s->choice_ids[nc + 1]] ||
         stage_choice_key(s, s->choice_ids[nc + 1], dst) > 0))
      break;
  }
  if (!s->all_scores && s->fast_winner < 0 && best_dst >= 0 && isfinite(best))
    s->fast_winner = best_dst;
}
/* Capacity-filtered LPT heap ordered by workload, count, then bucket ID. */
static int host_less(int a, int b, const double *loads, const int *counts) {
  return loads[a] < loads[b] ||
         (loads[a] == loads[b] &&
          (counts[a] < counts[b] || (counts[a] == counts[b] && a < b)));
}
static void host_down(int *heap, int n, int at, const double *loads,
                      const int *counts) {
  int value = heap[at];
  while (2 * at + 1 < n) {
    int child = 2 * at + 1;
    if (child + 1 < n && host_less(heap[child + 1], heap[child], loads, counts))
      child++;
    if (!host_less(heap[child], value, loads, counts))
      break;
    heap[at] = heap[child];
    at = child;
  }
  heap[at] = value;
}
#if defined(OPT_REM) && defined(__x86_64__) && defined(__GNUC__) &&            \
    !defined(__clang__)
static __attribute__((target("avx512f"))) void
remove_supply_prefix_avx512(double *cursor, size_t count, double work) {
  __m512d step = _mm512_set1_pd(work);
  while (count >= 32) {
    __m512d a = _mm512_loadu_pd(cursor + 1);
    __m512d b = _mm512_loadu_pd(cursor + 9);
    __m512d c = _mm512_loadu_pd(cursor + 17);
    __m512d d = _mm512_loadu_pd(cursor + 25);
    _mm512_storeu_pd(cursor, _mm512_sub_pd(a, step));
    _mm512_storeu_pd(cursor + 8, _mm512_sub_pd(b, step));
    _mm512_storeu_pd(cursor + 16, _mm512_sub_pd(c, step));
    _mm512_storeu_pd(cursor + 24, _mm512_sub_pd(d, step));
    cursor += 32;
    count -= 32;
  }
  while (count >= 8) {
    __m512d v = _mm512_loadu_pd(cursor + 1);
    _mm512_storeu_pd(cursor, _mm512_sub_pd(v, step));
    cursor += 8;
    count -= 8;
  }
  while (count--) {
    *cursor = cursor[1] - work;
    cursor++;
  }
}
#endif
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("default", "avx2", "arch=x86-64-v4")))
#endif
static void remove_supply_prefix(double *cursor, size_t count, double work) {
#if defined(OPT_REM) && defined(__x86_64__) && defined(__GNUC__) &&            \
    !defined(__clang__)
  if (count >= 32 && __builtin_cpu_supports("avx512f")) {
    remove_supply_prefix_avx512(cursor, count, work);
    return;
  }
#endif
  typedef double FourDoubles __attribute__((vector_size(32)));
  FourDoubles step = {work, work, work, work};
  while (count >= 16) {
    FourDoubles a, b, c, d;
    memcpy(&a, cursor + 1, sizeof(a));
    memcpy(&b, cursor + 5, sizeof(b));
    memcpy(&c, cursor + 9, sizeof(c));
    memcpy(&d, cursor + 13, sizeof(d));
    a -= step;
    b -= step;
    c -= step;
    d -= step;
    memcpy(cursor, &a, sizeof(a));
    memcpy(cursor + 4, &b, sizeof(b));
    memcpy(cursor + 8, &c, sizeof(c));
    memcpy(cursor + 12, &d, sizeof(d));
    cursor += 16;
    count -= 16;
  }
  while (count >= 4) {
    FourDoubles values;
    memcpy(&values, cursor + 1, sizeof(values));
    values -= step;
    memcpy(cursor, &values, sizeof(values));
    cursor += 4;
    count -= 4;
  }
  while (count--) {
    *cursor = cursor[1] - work;
    cursor++;
  }
}
static void stage_place(Stage *s, int grouped) {
  Context *c = s->c;
  int n = s->nj, b = s->b;
  if (b == 1) {
    for (int i = 0; i < n; i++)
      assign_one(s, s->jobs[i], 0, ASSIGN_FULL);
    return;
  }
  unsigned char *pending = alloc(c, c->n, 1);
  for (int i = 0; i < n; i++)
    pending[s->jobs[i]] = 1;
  int *group = alloc(c, n, sizeof(int)), *ordered = alloc(c, n, sizeof(int)),
      *nodes = alloc(c, b, sizeof(int));
  int *node_positions = alloc(c, b, sizeof(int));
  int *trialowner = alloc(c, n, sizeof(int)),
      *trialjobs = alloc(c, n, sizeof(int)), *tc = alloc(c, b, sizeof(int));
  int *heap = alloc(c, b, sizeof(int)), *offsets = alloc(c, b + 1, sizeof(int)),
      *cursors = alloc(c, b, sizeof(int));
  double *tl = alloc(c, b, sizeof(double)),
         *supply = alloc(c, n, sizeof(double)),
         *low = alloc(c, n + 1, sizeof(double)), *high = NULL;
  /* Supply order is immutable; only membership changes between sequences. */
  int *supplyjobs = alloc(c, n, sizeof(int));
  for (int i = 0; i < n; i++)
    s->pairs[i] = (Pair){c->w[s->jobs[i]], s->jobs[i]};
  pair_sort(s->pairs, n);
  for (int i = 0; i < n; i++)
    supplyjobs[i] = s->pairs[i].id;
  if (n == c->n && !c->work_order) {
    c->work_order = alloc(c, n, sizeof(int));
    memcpy(c->work_order, supplyjobs, (size_t)n * sizeof(int));
  }
  int groups = grouped ? c->ng : 0;
  int sorted_n = n, sequence_n = grouped ? c->n : 0;
  /* Reuse subtractively updated prefixes only when every sum stays exact. */
  int reusable = 1, block_ns = 0, block_valid = 0;
  double total = 0;
  for (int i = 0; i < n; i++) {
    double work = c->w[s->jobs[i]];
    total += work;
    if (work != floor(work))
      reusable = 0;
  }
  if (total > 9007199254740992.0)
    reusable = 0;
  int *sequence_jobs = alloc(c, sequence_n, sizeof(int));
  int *sequence_pos = alloc(c, sequence_n, sizeof(int));
  double *block_low = low;
  double *sequence_low = alloc(c, sequence_n + 1, sizeof(double));
  if (sequence_n) {
    memcpy(sequence_jobs, c->supplyorder, sequence_n * sizeof(int));
    for (int i = 0; i < sequence_n; i++) {
      sequence_low[i + 1] = sequence_low[i] + c->w[sequence_jobs[i]];
      sequence_pos[sequence_jobs[i]] = i;
    }
  }
  SequenceSupply tree = {0};
  if (grouped && reusable && sequence_n <= INT_MAX / 2) {
    tree.base = 1;
    while (tree.base < sequence_n)
      tree.base *= 2;
    tree.counts = alloc(c, (size_t)2 * tree.base, sizeof(int));
    tree.sums = alloc(c, (size_t)2 * tree.base, sizeof(double));
    tree.stamp = alloc(c, sequence_n + 1, sizeof(int));
    tree.original = alloc(c, sequence_n + 1, sizeof(double));
    memcpy(tree.original, sequence_low,
           (size_t)(sequence_n + 1) * sizeof(double));
    for (int i = 0; i < sequence_n; i++) {
      tree.counts[tree.base + i] = 1;
      tree.sums[tree.base + i] = c->w[sequence_jobs[i]];
    }
    for (int i = tree.base - 1; i; i--) {
      tree.counts[i] = tree.counts[2 * i] + tree.counts[2 * i + 1];
      tree.sums[i] = tree.sums[2 * i] + tree.sums[2 * i + 1];
    }
  }
  for (int r = 0; r < b; r++)
    nodes[r] = node_positions[r] = r;
  for (int gi = 0; gi <= groups; gi++) {
    int ng = 0, accepted = 0;
    if (gi < groups) {
      for (int64_t e = c->goff[gi]; e < c->goff[gi + 1]; e++)
        if (pending[c->groupjobs[e]])
          group[ng++] = c->groupjobs[e];
      if (!ng)
        continue;
      if (s->present && s->host_dirty &&
          !(s->host_dirty & (s->host_dirty - 1))) {
        int node = __builtin_ctzll(s->host_dirty), at = node_positions[node];
        while (at + 1 < b &&
               host_less(nodes[at + 1], node, s->loads, s->counts)) {
          nodes[at] = nodes[at + 1];
          node_positions[nodes[at]] = at;
          at++;
        }
        nodes[at] = node;
        node_positions[node] = at;
      } else if (!s->present || s->host_dirty) {
        for (int r = 1; r < b; r++) {
          int node = nodes[r], at = r;
          while (at && host_less(node, nodes[at - 1], s->loads, s->counts)) {
            nodes[at] = nodes[at - 1];
            at--;
          }
          nodes[at] = node;
        }
        for (int r = 0; r < b; r++)
          node_positions[nodes[r]] = r;
      }
      s->host_dirty = 0;
      int first = 1;
      for (int64_t e = c->goff[gi]; e < c->goff[gi + 1]; e++) {
        int job = c->groupjobs[e];
        if (!pending[job])
          first = MAX2(first, node_positions[s->owner[job]] + 1);
      }
      for (int i = 0; i < ng; i++)
        pending[group[i]] = 0;
      int ns = sequence_n;
      low = sequence_low;
      high = NULL;
      if (tree.base) {
        tree.generation++;
        int first_pos = sequence_pos[group[0]], last_pos = first_pos;
        for (int i = 1; i < ng; i++) {
          int pos = sequence_pos[group[i]];
          first_pos = MIN2(first_pos, pos);
          last_pos = MAX2(last_pos, pos);
        }
        if (last_pos - first_pos + 1 == ng) {
          int left = tree.base + first_pos, right = tree.base + last_pos;
          memset(tree.counts + left, 0, (size_t)ng * sizeof(int));
          memset(tree.sums + left, 0, (size_t)ng * sizeof(double));
          for (left /= 2, right /= 2; left; left /= 2, right /= 2) {
            for (int at = left; at <= right; at++) {
              tree.counts[at] = tree.counts[2 * at] + tree.counts[2 * at + 1];
              tree.sums[at] = tree.sums[2 * at] + tree.sums[2 * at + 1];
            }
          }
        } else {
          for (int i = 0; i < ng; i++) {
            int job = group[i];
            for (int at = tree.base + sequence_pos[job]; at; at /= 2) {
              tree.counts[at]--;
              tree.sums[at] -= c->w[job];
            }
          }
        }
        ns -= ng;
        sequence_prefix(&tree, low, ns);
      } else {
        ns = sequence_n;
        for (int i = 0; i < ng; i++)
          ns = MIN2(ns, sequence_pos[group[i]]);
        double removed = 0;
        low = sequence_low;
        high = NULL;
        for (int i = ns; i < sequence_n; i++) {
          int job = sequence_jobs[i];
          if (pending[job]) {
            low[ns + 1] = low[i + 1] - removed;
            sequence_pos[job] = ns;
            sequence_jobs[ns++] = job;
          } else {
            removed += c->w[job];
          }
        }
      }
      sequence_n = ns;
      int packing_bad = s->group_size > 1 && s->target > 0 &&
                        s->packing_max / (s->target / s->group_size) > 1 + TOL;
      /* The rightmost failure fixes the same minimum host prefix. */
      if (s->target && !packing_bad)
        for (int k = b - 1; k >= first; k--) {
          int r = nodes[k], gap = MIN2(s->caps[r] - s->counts[r], ns);
          double upper = s->loads[r] + (sequence_prefix(&tree, low, ns) -
                                        sequence_prefix(&tree, low, ns - gap));
          double upper_ratio = upper > 0 ? s->target / upper : INFINITY;
          if (s->exact_work && upper_ratio > 1 + TOL) {
            first = k + 1;
            break;
          }
          double value =
              MAX2((s->loads[r] + sequence_prefix(&tree, low, gap)) / s->target,
                   upper_ratio);
          if (value > 1 + TOL) {
            first = k + 1;
            break;
          }
        }
      double group_load = 0;
      for (int i = 0; i < ng; i++) {
        group_load += c->w[group[i]];
        s->pairs[i] = (Pair){-c->w[group[i]], group[i]};
      }
      pair_sort(s->pairs, ng);
      for (int i = 0; i < ng; i++)
        ordered[i] = s->pairs[i].id;
      int free_slots = 0;
      double prefix_load = 0;
      for (int k = 0; k < b && !packing_bad; k++) {
        int rank = nodes[k], size = k + 1;
        free_slots += s->caps[rank] - s->counts[rank];
        prefix_load += s->loads[rank];
        if (size == b)
          break;
        if (size < first || free_slots < ng)
          continue;
        int slots = free_slots - ng;
        double load = prefix_load + group_load, goal = size * s->target;
        if (goal &&
            (load + sequence_prefix(&tree, low, slots) > goal * (1 + TOL) ||
             (load + (sequence_prefix(&tree, low, ns) -
                      sequence_prefix(&tree, low, ns - slots))) *
                     (1 + TOL) <
                 goal))
          continue;
        memcpy(tc, s->counts, b * sizeof(int));
        memcpy(tl, s->loads, b * sizeof(double));
        if (size == 1) {
          for (int i = 0; i < ng; i++)
            trialowner[i] = rank;
          tc[rank] += ng;
          tl[rank] += group_load;
        } else {
          int nh = 0;
          for (int t = 0; t < size; t++)
            if (tc[nodes[t]] < s->caps[nodes[t]])
              heap[nh++] = nodes[t];
          for (int t = nh / 2; t-- > 0;)
            host_down(heap, nh, t, tl, tc);
          for (int i = 0; i < ng; i++) {
            if (!nh)
              fail(c, "native group capacity failure");
            int host = heap[0];
            trialowner[i] = host;
            tc[host]++;
            tl[host] += c->w[ordered[i]];
            if (tc[host] == s->caps[host])
              heap[0] = heap[--nh];
            if (nh)
              host_down(heap, nh, 0, tl, tc);
          }
        }
        offsets[0] = 0;
        for (int r = 0; r < b; r++) {
          offsets[r + 1] = offsets[r] + tc[r] - s->counts[r];
          cursors[r] = offsets[r];
        }
        for (int i = 0; i < ng; i++)
          trialjobs[cursors[trialowner[i]]++] = ordered[i];
        int stable =
                s->counts[rank] < s->caps[rank] && tc[rank] == s->counts[rank],
            packing_ok = 1;
        for (int t = 0; t < size; t++) {
          int host = nodes[t], nt = offsets[host + 1] - offsets[host];
          if (nt &&
              packing_ratio(s, host, trialjobs + offsets[host], nt) > 1 + TOL) {
            packing_ok = 0;
            break;
          }
        }
        if (packing_ok && required(s, tc, tl, ns, low, high, &tree) <= 0) {
          if (size == 1) {
            assign_group(s, group, ng, rank);
          } else {
            for (int t = 0; t < size; t++) {
              int host = nodes[t];
              assign_group(s, trialjobs + offsets[host],
                           offsets[host + 1] - offsets[host], host);
            }
          }
          accepted = 1;
          break;
        }
        if (stable)
          break;
      }
      if (accepted) {
        block_valid = 0;
        continue;
      }
      for (int i = 0; i < ng; i++)
        pending[group[i]] = 1;
    } else {
      for (int i = 0; i < n; i++)
        if (pending[s->jobs[i]])
          group[ng++] = s->jobs[i];
    }
    int ns = block_ns;
    low = block_low;
    if (!block_valid) {
      ns = 0;
      for (int i = 0; i < sorted_n; i++) {
        int job = supplyjobs[i];
        if (pending[job]) {
          supplyjobs[ns] = job;
          supply[ns++] = c->w[job];
        }
      }
      sorted_n = ns;
      low = block_low;
      low[0] = 0;
      for (int j = 0; j < ns; j++)
        low[j + 1] = low[j] + supply[j];
    }

    if (gi == groups) {
      for (int i = 0; i < ng; i++)
        s->pairs[i] = (Pair){-c->w[group[i]], group[i]};
      pair_sort(s->pairs, ng);
      for (int i = 0; i < ng; i++)
        ordered[i] = s->pairs[i].id;
    }
    for (int i = 0; i < ng; i++) {
      int job = ordered[i];
      double work = c->w[job];
      pending[job] = 0;
      if (ns <= 0)
        fail(c, "empty native supply");
      if (work == (s->exact_work ? low[ns] - low[ns - 1] : supply[ns - 1])) {
        ns--;
        s->supply_cutoff = ns;

      } else {
        int left = 0, right = ns;
        while (left < right) {
          int mid = (left + right) / 2;
          if ((s->exact_work ? low[mid + 1] - low[mid] : supply[mid]) < work)
            left = mid + 1;
          else
            right = mid;
        }
        if (left >= ns ||
            (s->exact_work ? low[left + 1] - low[left] : supply[left]) != work)
          fail(c, "native supply removal mismatch");
        if (!s->exact_work)
          memmove(supply + left, supply + left + 1,
                  (ns - left - 1) * sizeof(double));
        ns--;
        s->supply_cutoff = left;
        /* Independent subtractions avoid a serial prefix rebuild. */
        remove_supply_prefix(low + left + 1, (size_t)(ns - left), work);
      }
      if (s->present && s->available && !(s->available & (s->available - 1))) {
        assign_one(s, job, __builtin_ctzll(s->available), ASSIGN_FULL);
        continue;
      }
      pending_costs(s, job);
      pending_scores(s, job, ns, low, low, -1);
      int winner = s->fast_winner;
      if (winner < 0) {
#ifdef OPT_PS64
        int best_pos = 2, best_cnt = 0;
        double best_x = INFINITY, best_pk = INFINITY, best_tot = INFINITY,
               best_ld = INFINITY;
        for (int pass = 0; pass < 2 && winner < 0; pass++) {
          for (int r = 0; r < b; r++) {
            if (s->counts[r] >= s->caps[r])
              continue;
            double x = s->scores[r];
            if (!pass && s->exact_work && isinf(x))
              continue;
            int pos = x > 0;
            double pk = s->peaks[r], tot = s->totals[r], ld = s->loads[r];
            int cnt = s->counts[r];
            int better = 0;
            if (winner < 0)
              better = 1;
            else if (pos != best_pos)
              better = pos < best_pos;
            else if (!pos) {
              if (pk != best_pk)
                better = pk < best_pk;
              else if (tot != best_tot)
                better = tot < best_tot;
              else if (ld != best_ld)
                better = ld < best_ld;
              else if (cnt != best_cnt)
                better = cnt < best_cnt;
              else
                better = r < winner;
            } else {
              if (x != best_x)
                better = x < best_x;
              else if (pk != best_pk)
                better = pk < best_pk;
              else if (tot != best_tot)
                better = tot < best_tot;
              else if (ld != best_ld)
                better = ld < best_ld;
              else
                better = r < winner;
            }
            if (better) {
              winner = r;
              best_pos = pos;
              best_x = x;
              best_pk = pk;
              best_tot = tot;
              best_ld = ld;
              best_cnt = cnt;
            }
          }
        }
#else
        double best[6] = {0};
        for (int pass = 0; pass < 2 && winner < 0; pass++)
          for (int r = 0; r < b; r++)
            if (s->counts[r] < s->caps[r] &&
                (pass || !s->exact_work || !isinf(s->scores[r]))) {
              double x = s->scores[r], key[6];
              if (x <= 0) {
                double v[6] = {0,           s->peaks[r],  s->totals[r],
                               s->loads[r], s->counts[r], r};
                memcpy(key, v, sizeof(key));
              } else {
                double v[6] = {1, x, s->peaks[r], s->totals[r], s->loads[r], r};
                memcpy(key, v, sizeof(key));
              }
              if (winner < 0 || lex(key, best, 6) < 0) {
                winner = r;
                memcpy(best, key, sizeof(best));
              }
            }
#endif
      }
      if (winner < 0)
        fail(c, "no native destination");
      assign_one(s, job, winner, ASSIGN_FULL);
    }
    block_ns = ns;
    block_valid = reusable;
  }
  release(c, pending);
  release(c, group);
  release(c, ordered);
  release(c, nodes);
  release(c, node_positions);
  release(c, trialowner);
  release(c, trialjobs);
  release(c, tc);
  release(c, heap);
  release(c, offsets);
  release(c, cursors);
  release(c, tl);
  release(c, sequence_jobs);
  release(c, supplyjobs);
  release(c, supply);
  release(c, block_low);
  release(c, sequence_low);
  release(c, sequence_pos);
  release(c, tree.counts);
  release(c, tree.sums);
  release(c, tree.stamp);
  release(c, tree.original);
}
/* Hybrid communication for global repair. Packed bits represent exact disjoint
 * KV pieces; a probe updates only affected node rows/columns and local rails.
 */
typedef struct {
  Context *c;
  int words, d;
  uint64_t *needed, *rn, *no, *nn, *rails, *unique, *node_unique;
  int *owner, *owner_node, *unique_valid, *node_unique_valid;
  int64_t *send, *recv, *ri, *intra;
  uint64_t *nr0, *nr1, *node_union, *nn0, *nn1, *rail0, *rail1;
  int64_t *ts, *tr, *ti, *newri;
} Traffic;
static int metric_cmp(const int64_t *a, const int64_t *b, int n) {
  for (int i = 0; i < n; i++) {
    if (a[i] < b[i])
      return -1;
    if (a[i] > b[i])
      return 1;
  }
  return 0;
}
static int64_t intersection(Traffic *t, const uint64_t *a, const uint64_t *b,
                            int invert) {
  int64_t total = 0;
  for (int w = 0; w < t->words; w++) {
    uint64_t bits = a[w] & (invert ? ~b[w] : b[w]);
    while (bits) {
      int p = w * 64 + __builtin_ctzll(bits);
      bits &= bits - 1;
      total += t->c->plen[p];
    }
  }
  return total;
}
static const uint64_t *traffic_job_bits(Traffic *t, int job, int *first,
                                        int *count) {
  Context *c = t->c;
  if (c->need_bits) {
    *first = c->need_shift[job] / 64;
    *count = (int)(c->noff[job + 1] - c->noff[job]);
    return t->needed + c->noff[job];
  }
  *first = 0;
  *count = t->words;
  return t->needed + (size_t)job * t->words;
}
static void combine_rank(Traffic *t, const int *parts, int rank, int remove,
                         int replacement, uint64_t *out) {
  Context *c = t->c;
  int first, count;
  int off = c->rank_offs[rank], cap = c->rank_caps[rank];
  if (remove >= 0) {
    uint64_t *unique = t->unique + (size_t)rank * t->words;
    if (!t->unique_valid[rank]) {
      /* Only a dependency used by exactly one resident job can disappear. */
      memset(unique, 0, t->words * sizeof(uint64_t));
      memset(out, 0, t->words * sizeof(uint64_t));
      for (int i = 0; i < cap; i++) {
        int j = parts[off + i];
        const uint64_t *bits = traffic_job_bits(t, j, &first, &count);
        for (int w = 0; w < count; w++) {
          int at = first + w;
          unique[at] = (unique[at] & ~bits[w]) | (bits[w] & ~out[at]);
          out[at] |= bits[w];
        }
      }
      t->unique_valid[rank] = 1;
    }
    memcpy(out, t->rn + (size_t)rank * t->words, t->words * sizeof(uint64_t));
    const uint64_t *bits = traffic_job_bits(t, remove, &first, &count);
    for (int w = 0; w < count; w++)
      out[first + w] &= ~(bits[w] & unique[first + w]);
    bits = traffic_job_bits(t, replacement, &first, &count);
    for (int w = 0; w < count; w++)
      out[first + w] |= bits[w];
    return;
  }
  memset(out, 0, t->words * sizeof(uint64_t));
  for (int i = 0; i < cap; i++) {
    int j = parts[off + i];
    const uint64_t *bits = traffic_job_bits(t, j, &first, &count);
    for (int w = 0; w < count; w++)
      out[first + w] |= bits[w];
  }
}
static void traffic_key(Traffic *t, const int64_t *send, const int64_t *recv,
                        const int64_t *intra, int64_t *out) {
  memset(out, 0, 5 * sizeof(int64_t));
  for (int d = 0; d < t->d; d++) {
    int64_t peak = MAX2(send[d], recv[d]);
    out[0] = MAX2(out[0], peak);
    out[1] += send[d];
    out[2] = MAX2(out[2], intra[d]);
    out[3] += intra[d];
    out[4] += peak;
  }
}
static Traffic *traffic_new(Context *c, const int *parts) {
  Traffic *t = alloc(c, 1, sizeof(Traffic));
  t->c = c;
  t->words = (c->np + 63) / 64;
  t->d = c->ranks / c->domain;
  int reuse = c->placed_need != NULL;
  for (int r = 0; reuse && r < c->ranks; r++)
    for (int i = 0; i < c->rank_caps[r]; i++)
      if (c->placed_owner[parts[c->rank_offs[r] + i]] != r) {
        reuse = 0;
        break;
      }
#define NEW(f, n, type) t->f = alloc(c, (size_t)(n), sizeof(type))
  if (c->need_bits)
    t->needed = c->need_bits;
  else
    NEW(needed, (size_t)c->n * t->words, uint64_t);
  if (reuse) {
    t->rn = c->placed_need;
    c->placed_need = NULL;
  } else
    NEW(rn, (size_t)c->ranks * t->words, uint64_t);
  NEW(unique, (size_t)c->ranks * t->words, uint64_t);
  NEW(unique_valid, c->ranks, int);
  NEW(owner, c->n, int);
  NEW(owner_node, c->n, int);
  NEW(no, (size_t)t->d * t->words, uint64_t);
  NEW(nn, (size_t)t->d * t->words, uint64_t);
  NEW(rails, (size_t)c->domain * t->words, uint64_t);
  NEW(node_unique, (size_t)t->d * t->words, uint64_t);
  NEW(node_unique_valid, t->d, int);
  NEW(send, t->d, int64_t);
  NEW(recv, t->d, int64_t);
  NEW(ri, c->ranks, int64_t);
  NEW(intra, t->d, int64_t);
  NEW(nr0, t->words, uint64_t);
  NEW(nr1, t->words, uint64_t);
  NEW(node_union, t->words, uint64_t);
  NEW(nn0, t->words, uint64_t);
  NEW(nn1, t->words, uint64_t);
  NEW(rail0, t->words, uint64_t);
  NEW(rail1, t->words, uint64_t);
  NEW(ts, t->d, int64_t);
  NEW(tr, t->d, int64_t);
  NEW(ti, t->d, int64_t);
  NEW(newri, c->ranks, int64_t);
#undef NEW
  if (c->need_bits) {
    /* Placement omits self-owned dependencies; restore them for exact sets. */
    for (int p = 0; p < c->np; p++) {
      int owner = c->powner[p], first = c->first_consumer[p];
      if (owner >= first && owner - first < c->coff[p + 1] - c->coff[p]) {
        t->needed[c->noff[owner] + (p - c->need_shift[owner]) / 64] |=
            UINT64_C(1) << (p % 64);
        if (reuse)
          t->rn[(size_t)c->placed_owner[owner] * t->words + p / 64] |=
              UINT64_C(1) << (p % 64);
      }
    }
  } else {
    for (int p = 0; p < c->np; p++)
      for (int64_t e = c->coff[p]; e < c->coff[p + 1]; e++)
        t->needed[(size_t)consumer_at(c, p, e) * t->words + p / 64] |=
            UINT64_C(1) << (p % 64);
  }
  for (int rank = 0; rank < c->ranks; rank++) {
    uint64_t *rn = t->rn + (size_t)rank * t->words,
             *nn = t->nn + (size_t)(rank / c->domain) * t->words;
    if (!reuse)
      combine_rank(t, parts, rank, -1, -1, rn);
    for (int w = 0; w < t->words; w++)
      nn[w] |= rn[w];
    for (int i = 0; i < c->rank_caps[rank]; i++) {
      int job = parts[c->rank_offs[rank] + i];
      t->owner[job] = rank;
      t->owner_node[job] = rank / c->domain;
      for (int64_t e = c->ooff[job]; e < c->ooff[job + 1]; e++) {
        int p = c->opieces[e];
        uint64_t bit = UINT64_C(1) << (p % 64);
        t->no[(size_t)(rank / c->domain) * t->words + p / 64] |= bit;
        t->rails[(size_t)(rank % c->domain) * t->words + p / 64] |= bit;
      }
    }
  }
  if (reuse) {
    int R = c->ranks;
    for (int r = 0; r < R; r++) {
      int node = r / c->domain;
      t->send[node] += c->placed_traffic[r];
      t->recv[node] += c->placed_traffic[R + r];
      t->ri[r] = c->placed_traffic[3 * R + r];
      t->intra[node] += t->ri[r];
    }
  } else {
    for (int dst = 0; dst < t->d; dst++) {
      const uint64_t *need = t->nn + (size_t)dst * t->words,
                     *owned = t->no + (size_t)dst * t->words;
      for (int w = 0; w < t->words; w++) {
        uint64_t bits = need[w] & ~owned[w];
        while (bits) {
          int p = w * 64 + __builtin_ctzll(bits);
          bits &= bits - 1;
          int src = t->owner_node[c->powner[p]];
          t->send[src] += c->plen[p];
          t->recv[dst] += c->plen[p];
        }
      }
    }
    for (int r = 0; r < c->ranks; r++) {
      t->ri[r] = intersection(t, t->rn + (size_t)r * t->words,
                              t->rails + (size_t)(r % c->domain) * t->words, 1);
      t->intra[r / c->domain] += t->ri[r];
    }
  }
  release(c, c->placed_need);
  release(c, c->placed_owner);
  release(c, c->placed_traffic);
  c->placed_need = NULL;
  c->placed_owner = NULL;
  c->placed_traffic = NULL;
  return t;
}
static void toggle_owned(Traffic *t, uint64_t *a, uint64_t *b, int job) {
  Context *c = t->c;
  for (int64_t e = c->ooff[job]; e < c->ooff[job + 1]; e++) {
    int p = c->opieces[e];
    uint64_t bit = UINT64_C(1) << (p % 64);
    a[p / 64] ^= bit;
    b[p / 64] ^= bit;
  }
}
static void traffic_probe(Traffic *t, const int *parts, int src, int dst,
                          int first, int second, int64_t *key, int commit,
                          const int64_t *limit) {
  Context *c = t->c;
  int a = src / c->domain, b = dst / c->domain, x = src % c->domain,
      y = dst % c->domain, W = t->words;
  size_t bytes = (size_t)W * sizeof(uint64_t);
  int begin[4], end[4], ranges = 0;
  for (int side = 0; side < 2; side++) {
    int job = side ? second : first, start, count;
    traffic_job_bits(t, job, &start, &count);
    if (count) {
      begin[ranges] = start;
      end[ranges++] = start + count;
    }
    if (c->ooff[job + 1] > c->ooff[job]) {
      begin[ranges] = c->opieces[c->ooff[job]] / 64;
      end[ranges++] = c->opieces[c->ooff[job + 1] - 1] / 64 + 1;
    }
  }
  for (int i = 1; i < ranges; i++) {
    int lo = begin[i], hi = end[i], j = i;
    while (j && begin[j - 1] > lo) {
      begin[j] = begin[j - 1];
      end[j] = end[j - 1];
      j--;
    }
    begin[j] = lo;
    end[j] = hi;
  }
  int merged = 0;
  for (int i = 0; i < ranges; i++) {
    if (merged && begin[i] <= end[merged - 1])
      end[merged - 1] = MAX2(end[merged - 1], end[i]);
    else {
      begin[merged] = begin[i];
      end[merged++] = end[i];
    }
  }
  ranges = merged;
  combine_rank(t, parts, src, first, second, t->nr0);
  combine_rank(t, parts, dst, second, first, t->nr1);
  memcpy(t->ts, t->send, t->d * sizeof(int64_t));
  memcpy(t->tr, t->recv, t->d * sizeof(int64_t));
  memcpy(t->ti, t->intra, t->d * sizeof(int64_t));
  if (a != b) {
    for (int side = 0; side < 2; side++) {
      int node = side ? b : a, rank = side ? dst : src;
      uint64_t *unique = t->node_unique + (size_t)node * W;
      if (!t->node_unique_valid[node]) {
        memset(unique, 0, bytes);
        memset(t->node_union, 0, bytes);
        for (int k = 0; k < c->domain; k++) {
          const uint64_t *need = t->rn + (size_t)(node * c->domain + k) * W;
          for (int w = 0; w < W; w++) {
            unique[w] = (unique[w] & ~need[w]) | (need[w] & ~t->node_union[w]);
            t->node_union[w] |= need[w];
          }
        }
        t->node_unique_valid[node] = 1;
      }
      const uint64_t *old = t->nn + (size_t)node * W,
                     *rankneed = t->rn + (size_t)rank * W;
      const uint64_t *next = side ? t->nr1 : t->nr0;
      uint64_t *out = side ? t->nn1 : t->nn0;
      memcpy(out, old, bytes);
      for (int range = 0; range < ranges; range++)
        for (int w = begin[range]; w < end[range]; w++)
          out[w] = (old[w] & ~(rankneed[w] & unique[w])) | next[w];
    }
    /* Move ownership against the old consumer-node sets first. */
    for (int side = 0; side < 2; side++) {
      int job = side ? second : first;
      int from = side ? b : a, to = side ? a : b;
      for (int64_t e = c->ooff[job]; e < c->ooff[job + 1]; e++) {
        int p = c->opieces[e], word = p / 64;
        uint64_t bit = UINT64_C(1) << (p % 64);
        int64_t len = c->plen[p];
        for (int node = 0; node < t->d; node++) {
          if (!(t->nn[(size_t)node * W + word] & bit))
            continue;
          if (from != node) {
            t->ts[from] -= len;
            t->tr[node] -= len;
          }
          if (to != node) {
            t->ts[to] += len;
            t->tr[node] += len;
          }
        }
      }
    }
    /* Only changed consumer bits contribute, using the new ownership. */
    for (int side = 0; side < 2; side++) {
      int node = side ? b : a;
      const uint64_t *old = t->nn + (size_t)node * W;
      const uint64_t *next = side ? t->nn1 : t->nn0;
      for (int range = 0; range < ranges; range++)
        for (int w = begin[range]; w < end[range]; w++) {
          uint64_t changed = old[w] ^ next[w];
          while (changed) {
            int bit = __builtin_ctzll(changed), p = w * 64 + bit;
            changed &= changed - 1;
            int job = c->powner[p];
            int from = job == first    ? b
                       : job == second ? a
                                       : t->owner_node[job];
            if (from == node)
              continue;
            int64_t delta =
                (next[w] & (UINT64_C(1) << bit)) ? c->plen[p] : -c->plen[p];
            t->ts[from] += delta;
            t->tr[node] += delta;
          }
        }
    }
  }
  if (limit && a != b) {
    int64_t peak = 0, total = 0, sum = 0;
    for (int node = 0; node < t->d; node++) {
      int64_t value = MAX2(t->ts[node], t->tr[node]);
      peak = MAX2(peak, value);
      total += t->ts[node];
      sum += value;
    }
    if (peak > limit[0] || total > limit[1] || sum > limit[4]) {
      key[0] = peak;
      key[1] = total;
      key[2] = key[3] = 0;
      key[4] = sum;
      return;
    }
  }
  if (x != y) {
    memcpy(t->rail0, t->rails + (size_t)x * W, bytes);
    memcpy(t->rail1, t->rails + (size_t)y * W, bytes);
    toggle_owned(t, t->rail0, t->rail1, first);
    toggle_owned(t, t->rail0, t->rail1, second);
  }
  memcpy(t->newri, t->ri, c->ranks * sizeof(int64_t));
  if (x != y) {
    /* Other ranks keep their dependencies; only the two moved owners matter. */
    for (int side = 0; side < 2; side++) {
      int job = side ? second : first;
      int from = side ? y : x, to = side ? x : y;
      for (int64_t e = c->ooff[job]; e < c->ooff[job + 1]; e++) {
        int p = c->opieces[e], word = p / 64;
        uint64_t bit = UINT64_C(1) << (p % 64);
        for (int node = 0; node < t->d; node++) {
          int lost = node * c->domain + from, gained = node * c->domain + to;
          if (lost != src && lost != dst &&
              (t->rn[(size_t)lost * W + word] & bit))
            t->newri[lost] += c->plen[p];
          if (gained != src && gained != dst &&
              (t->rn[(size_t)gained * W + word] & bit))
            t->newri[gained] -= c->plen[p];
        }
      }
    }
  }
  for (int side = 0; side < 2; side++) {
    int rank = side ? dst : src, rail = rank % c->domain;
    const uint64_t *oldneed = t->rn + (size_t)rank * W;
    const uint64_t *need = side ? t->nr1 : t->nr0;
    const uint64_t *oldown = t->rails + (size_t)rail * W;
    const uint64_t *own = x == y ? oldown : side ? t->rail1 : t->rail0;
    for (int range = 0; range < ranges; range++)
      for (int w = begin[range]; w < end[range]; w++) {
        uint64_t old = oldneed[w] & ~oldown[w], next = need[w] & ~own[w];
        uint64_t changed = old ^ next;
        while (changed) {
          int bit = __builtin_ctzll(changed), p = w * 64 + bit;
          changed &= changed - 1;
          t->newri[rank] +=
              (next & (UINT64_C(1) << bit)) ? c->plen[p] : -c->plen[p];
        }
      }
  }
  if (x != y) {
    for (int node = 0; node < t->d; node++) {
      int rx = node * c->domain + x, ry = node * c->domain + y;
      t->ti[node] += t->newri[rx] - t->ri[rx] + t->newri[ry] - t->ri[ry];
    }
  } else {
    t->ti[a] += t->newri[src] - t->ri[src];
    t->ti[b] += t->newri[dst] - t->ri[dst];
  }
  traffic_key(t, t->ts, t->tr, t->ti, key);
  if (!commit)
    return;
  t->owner[first] = dst;
  t->owner[second] = src;
  t->owner_node[first] = b;
  t->owner_node[second] = a;
  t->unique_valid[src] = t->unique_valid[dst] = 0;
  t->node_unique_valid[a] = t->node_unique_valid[b] = 0;
  memcpy(t->rn + (size_t)src * W, t->nr0, bytes);
  memcpy(t->rn + (size_t)dst * W, t->nr1, bytes);
  if (a != b) {
    memcpy(t->nn + (size_t)a * W, t->nn0, bytes);
    memcpy(t->nn + (size_t)b * W, t->nn1, bytes);
  }
  if (x != y) {
    memcpy(t->rails + (size_t)x * W, t->rail0, bytes);
    memcpy(t->rails + (size_t)y * W, t->rail1, bytes);
  }
  if (x != y) {
    for (int node = 0; node < t->d; node++) {
      int rx = node * c->domain + x, ry = node * c->domain + y;
      t->ri[rx] = t->newri[rx];
      t->ri[ry] = t->newri[ry];
    }
  } else {
    t->ri[src] = t->newri[src];
    t->ri[dst] = t->newri[dst];
  }
  memcpy(t->send, t->ts, t->d * sizeof(int64_t));
  memcpy(t->recv, t->tr, t->d * sizeof(int64_t));
  memcpy(t->intra, t->ti, t->d * sizeof(int64_t));
}
static void traffic_free(Traffic *t) {
  Context *c = t->c;
#define FREE(f) release(c, t->f)
  if (t->needed != c->need_bits)
    FREE(needed);
  FREE(rn);
  FREE(unique);
  FREE(unique_valid);
  FREE(owner);
  FREE(owner_node);
  FREE(no);
  FREE(nn);
  FREE(rails);
  FREE(node_unique);
  FREE(node_unique_valid);
  FREE(send);
  FREE(recv);
  FREE(ri);
  FREE(intra);
  FREE(nr0);
  FREE(nr1);
  FREE(node_union);
  FREE(nn0);
  FREE(nn1);
  FREE(rail0);
  FREE(rail1);
  FREE(ts);
  FREE(tr);
  FREE(ti);
  FREE(newri);

#undef FREE
  release(c, t);
}
typedef struct {
  int dst, fi, si;
  double peak, square;
} Swap;
static void swap_jobs(int *parts, const int *offs, int src, Swap s) {
  int *a = parts + offs[src] + s.fi, *b = parts + offs[s.dst] + s.si;
  int v = *a;
  *a = *b;
  *b = v;
}
static int hottest(const double *loads, int ranks) {
  int src = 0;
  for (int r = 1; r < ranks; r++)
    if (loads[r] > loads[src])
      src = r;
  return src;
}
static void compute_refine(Context *c, int *parts) {
  double *loads = alloc(c, c->ranks, sizeof(double));
  unsigned char *frozen = alloc(c, c->ranks, 1);
  double rem_total = 0;
  for (int r = 0; r < c->ranks; r++) {
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    for (int i = 0; i < cap; i++)
      loads[r] += c->w[parts[off + i]];
    rem_total += loads[r];
  }
  int rem_ranks = c->ranks;
  Traffic *t = NULL;
  int64_t cur_key[5] = {0};
  int swaps = 0;
  while (swaps < c->rounds && rem_ranks > 1) {
    int src = -1;
    for (int r = 0; r < c->ranks; r++)
      if (!frozen[r] && (src < 0 || loads[r] > loads[src]))
        src = r;
    if (src < 0)
      break;
    double oldmax = loads[src];
    double rem_mean = rem_total / rem_ranks;
    if ((rem_mean ? oldmax / rem_mean : 1.0) <= c->threshold)
      break;
    int peeled = (rem_ranks < c->ranks);
    int src_dom = src / c->domain;
    /* A3: Once an unbreakable heavy rank is frozen (global peak locked),
     * guard cross-domain swaps on remaining normal ranks so they do not
     * worsen cross-node traffic peak or total send. */
    if (peeled && !t) {
      t = traffic_new(c, parts);
      traffic_key(t, t->send, t->recv, t->intra, cur_key);
    }
    Swap candidates[8];
    int count = 0;
    double bestpeak = INFINITY, bestsquare = INFINITY;
    int src_off = c->rank_offs[src], src_cap = c->rank_caps[src];
    for (int dst = 0; dst < c->ranks; dst++)
      if (dst != src && !frozen[dst]) {
        double other = 0;
        for (int r = 0; r < c->ranks; r++)
          if (r != src && r != dst && !frozen[r])
            other = MAX2(other, loads[r]);
        int dst_off = c->rank_offs[dst], dst_cap = c->rank_caps[dst];
        int cross_dom = peeled && ((dst / c->domain) != src_dom);
        for (int i = 0; i < src_cap; i++)
          for (int j = 0; j < dst_cap; j++) {
            double delta = c->w[parts[src_off + i]] - c->w[parts[dst_off + j]];
            if (delta <= 0 || delta >= loads[src] - loads[dst])
              continue;
            double peak =
                MAX2(other, MAX2(loads[src] - delta, loads[dst] + delta));
            double square = 2 * delta * (delta + loads[dst] - loads[src]);
            if (peak > oldmax || square >= 0)
              continue;
            if (peak > bestpeak || (peak == bestpeak && square > bestsquare))
              continue;
            if (peak == bestpeak && square == bestsquare && count >= 8)
              continue;
            if (cross_dom) {
              int first = parts[src_off + i], second = parts[dst_off + j];
              int64_t pkey[5];
              traffic_probe(t, parts, src, dst, first, second, pkey, 0, NULL);
              if (pkey[0] > cur_key[0] || pkey[1] > cur_key[1])
                continue;
            }
            if (peak < bestpeak || (peak == bestpeak && square < bestsquare)) {
              bestpeak = peak;
              bestsquare = square;
              count = 0;
            }
            if (peak == bestpeak && square == bestsquare && count < 8)
              candidates[count++] = (Swap){dst, i, j, peak, square};
          }
      }
    if (!count) {
      frozen[src] = 1;
      rem_total -= loads[src];
      rem_ranks--;
      continue;
    }
    int winner = 0;
    int64_t bestkey[4] = {0};
    if (count > 1) {
      if (!t) {
        t = traffic_new(c, parts);
        traffic_key(t, t->send, t->recv, t->intra, cur_key);
      }
      for (int i = 0; i < count; i++) {
        Swap s = candidates[i];
        int first = parts[src_off + s.fi],
            second = parts[c->rank_offs[s.dst] + s.si];
        int64_t key[5];
        traffic_probe(t, parts, src, s.dst, first, second, key, 0, NULL);
        int order = i ? metric_cmp(key, bestkey, 4) : -1;
        Swap old = candidates[winner];
        int oldfirst = parts[src_off + old.fi],
            oldsecond = parts[c->rank_offs[old.dst] + old.si];
        if (order < 0 ||
            (order == 0 && (s.dst < old.dst ||
                            (s.dst == old.dst &&
                             (first < oldfirst ||
                              (first == oldfirst && second < oldsecond)))))) {
          winner = i;
          memcpy(bestkey, key, 4 * sizeof(int64_t));
        }
      }
    }
    Swap s = candidates[winner];
    int first = parts[src_off + s.fi],
        second = parts[c->rank_offs[s.dst] + s.si];
    if (t)
      traffic_probe(t, parts, src, s.dst, first, second, cur_key, 1, NULL);
    double delta = c->w[first] - c->w[second];
    swap_jobs(parts, c->rank_offs, src, s);
    loads[src] -= delta;
    loads[s.dst] += delta;
    swaps++;
  }
  if (t)
    traffic_free(t);
  release(c, frozen);
  release(c, loads);
}
static int comm_candidate(Context *c, const int *parts, const double *loads,
                          int src, int dst, int i, int j, double other,
                          Swap *out) {
  double delta = c->w[parts[c->rank_offs[src] + i]] -
                 c->w[parts[c->rank_offs[dst] + j]];
  if (delta < 0 || delta > loads[src] - loads[dst])
    return 0;
  double peak = MAX2(other, MAX2(loads[src] - delta, loads[dst] + delta));
  double square = 2 * delta * (delta + loads[dst] - loads[src]);
  if (peak > loads[src] || square > 0)
    return 0;
  *out = (Swap){dst, i, j, peak, square};
  return 1;
}
static void communication_refine(Context *c, int *parts) {
  int max_cap = c->n / c->ranks + (c->n % c->ranks ? 1 : 0);
  double *loads = alloc(c, c->ranks, sizeof(double));
  for (int r = 0; r < c->ranks; r++) {
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    for (int i = 0; i < cap; i++)
      loads[r] += c->w[parts[off + i]];
  }
  Traffic *t = NULL;
  int64_t current[5];
  double *other = alloc(c, c->ranks, sizeof(double));
  Pair *ordered = alloc(c, c->n, sizeof(Pair));
  size_t row_size = (size_t)c->ranks * (size_t)max_cap;
  int *row_counts = alloc(c, row_size, sizeof(int));
  int *cached_lo = alloc(c, row_size, sizeof(int)),
      *cached_hi = alloc(c, row_size, sizeof(int));
  unsigned char *cached_valid = alloc(c, c->ranks, 1);
  int previous_src = -1, previous_dst = -1, previous_fi = -1;
  for (int r = 0; r < c->ranks; r++) {
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    for (int j = 0; j < cap; j++)
      ordered[off + j] = (Pair){c->w[parts[off + j]], j};
    if (cap > 1)
      pair_sort(ordered + off, cap);
  }
  for (int round = 0; round < c->rounds; round++) {
    int src = hottest(loads, c->ranks);
    int src_off = c->rank_offs[src], src_cap = c->rank_caps[src];
    if (!src_cap)
      break;
    size_t count = 0;
    Swap s;
    double largest_other = 0, second_other = 0;
    int largest_rank = -1;
    for (int r = 0; r < c->ranks; r++) {
      if (r == src)
        continue;
      if (loads[r] > largest_other || largest_rank < 0) {
        second_other = largest_other;
        largest_other = loads[r];
        largest_rank = r;
      } else
        second_other = MAX2(second_other, loads[r]);
    }
    for (int dst = 0; dst < c->ranks; dst++) {
      if (dst == src)
        continue;
      int dst_off = c->rank_offs[dst], dst_cap = c->rank_caps[dst];
      if (!dst_cap) {
        for (int i = 0; i < src_cap; i++)
          row_counts[(size_t)dst * max_cap + i] = 0;
        cached_valid[dst] = 0;
        continue;
      }
      other[dst] = dst == largest_rank ? second_other : largest_other;
      const Pair *sorted = ordered + dst_off;
      /* Both interval endpoints advance monotonically in source weight order.
       */
      int lo = 0, hi = 0;
      double gap = loads[src] - loads[dst];
      /* Under this guard, delta in [0,gap] already implies nonincreasing
       * peak and squared load, including rounded floating-point addition. */
      int interval_only =
          loads[dst] + gap == loads[src] && other[dst] <= loads[src];
      /* After an accepted swap the source load cannot increase. For unchanged
       * destination rows, only the source's replaced slot needs a new interval;
       * every other lower endpoint can only advance, while its upper endpoint
       * stays fixed. Candidate counts and deterministic sampling stay
       * unchanged. */
      if (src == previous_src && dst != previous_dst && interval_only &&
          cached_valid[dst]) {
        for (int i = 0; i < src_cap; i++) {
          size_t row = (size_t)dst * max_cap + i;
          double weight = c->w[parts[src_off + i]];
          int low = cached_lo[row], high = cached_hi[row];
          if (i == previous_fi) {
            int left = 0, right = dst_cap;
            while (left < right) {
              int mid = (left + right) / 2;
              if (weight - sorted[mid].v > gap)
                left = mid + 1;
              else
                right = mid;
            }
            low = left;
            left = low;
            right = dst_cap;
            while (left < right) {
              int mid = (left + right) / 2;
              if (weight - sorted[mid].v >= 0)
                left = mid + 1;
              else
                right = mid;
            }
            high = left;
          } else
            while (low < high && weight - sorted[low].v > gap)
              low++;
          cached_lo[row] = low;
          cached_hi[row] = high;
          row_counts[row] = high - low;
          count += high - low;
        }
        continue;
      }
      cached_valid[dst] = interval_only;
      const Pair *source = ordered + src_off;
      for (int k = 0; k < src_cap; k++) {
        int i = source[k].id;
        double weight = source[k].v;
        if (interval_only) {
          while (lo < dst_cap && weight - sorted[lo].v > gap)
            lo++;
        } else
          while (lo < dst_cap && weight - sorted[lo].v >= 0 &&
                 !comm_candidate(c, parts, loads, src, dst, i, sorted[lo].id,
                                 other[dst], &s))
            lo++;
        hi = MAX2(hi, lo);
        while (hi < dst_cap && weight - sorted[hi].v >= 0)
          hi++;
        int n = hi - lo;
        cached_lo[(size_t)dst * max_cap + i] = lo;
        cached_hi[(size_t)dst * max_cap + i] = hi;
        row_counts[(size_t)dst * max_cap + i] = n;
        count += n;
      }
    }
    if (!count)
      break;
    Swap candidates[128];
    int nc = 0;
    size_t at = 0;
    for (int dst = 0; dst < c->ranks; dst++) {
      if (dst == src)
        continue;
      int dst_cap = c->rank_caps[dst];
      for (int i = 0; i < src_cap; i++) {
        int n = row_counts[(size_t)dst * max_cap + i];
        size_t target = count <= 128 ? at : (size_t)nc * count / 128;
        if (!n || nc == 128 || target >= at + n) {
          at += n;
          continue;
        }
        for (int j = 0; j < dst_cap; j++) {
          if (!comm_candidate(c, parts, loads, src, dst, i, j, other[dst], &s))
            continue;
          if (count <= 128 || (nc < 128 && at == (size_t)nc * count / 128))
            candidates[nc++] = s;
          at++;
        }
      }
    }
    if (!t) {
      t = traffic_new(c, parts);
      traffic_key(t, t->send, t->recv, t->intra, current);
    }
    int winner = -1;
    int64_t bestkey[5] = {0};
    for (int k = 0; k < nc; k++) {
      s = candidates[k];
      int first = parts[src_off + s.fi],
          second = parts[c->rank_offs[s.dst] + s.si];
      int64_t key[5];
      traffic_probe(t, parts, src, s.dst, first, second, key, 0, current);
      int allowed = 1;
      for (int m = 0; m < 5; m++)
        if (key[m] > current[m])
          allowed = 0;
      if (!allowed || (metric_cmp(key, current, 5) == 0 &&
                       s.peak == loads[src] && s.square == 0))
        continue;
      int take = winner < 0;
      if (!take) {
        Swap old = candidates[winner];
        int cmp = metric_cmp(key, bestkey, 4);
        if (cmp < 0)
          take = 1;
        else if (cmp == 0) {
          double a[2] = {s.peak, s.square}, b[2] = {old.peak, old.square};
          cmp = lex(a, b, 2);
          if (cmp < 0)
            take = 1;
          else if (cmp == 0) {
            if (key[4] < bestkey[4])
              take = 1;
            else if (key[4] == bestkey[4]) {
              int oldfirst = parts[src_off + old.fi],
                  oldsecond = parts[c->rank_offs[old.dst] + old.si];
              if (s.dst < old.dst ||
                  (s.dst == old.dst &&
                   (first < oldfirst ||
                    (first == oldfirst && second < oldsecond))))
                take = 1;
            }
          }
        }
      }
      if (take) {
        winner = k;
        memcpy(bestkey, key, sizeof(bestkey));
      }
    }
    if (winner < 0)
      break;
    s = candidates[winner];
    previous_src = src;
    previous_dst = s.dst;
    previous_fi = s.fi;
    int first = parts[src_off + s.fi],
        second = parts[c->rank_offs[s.dst] + s.si];
    traffic_probe(t, parts, src, s.dst, first, second, current, 1, NULL);
    double delta = c->w[first] - c->w[second];
    swap_jobs(parts, c->rank_offs, src, s);
    loads[src] -= delta;
    loads[s.dst] += delta;
    for (int side = 0; side < 2; side++) {
      int r = side ? s.dst : src;
      int r_off = c->rank_offs[r], r_cap = c->rank_caps[r];
      Pair *sorted = ordered + r_off;
      int changed = side ? s.si : s.fi, at = 0;
      while (sorted[at].id != changed)
        at++;
      Pair key = {c->w[parts[r_off + changed]], changed};
      if (at && pair_cmp(&key, sorted + at - 1) < 0) {
        do {
          sorted[at] = sorted[at - 1];
          at--;
        } while (at && pair_cmp(&key, sorted + at - 1) < 0);
      } else {
        while (at + 1 < r_cap && pair_cmp(&key, sorted + at + 1) > 0) {
          sorted[at] = sorted[at + 1];
          at++;
        }
      }
      sorted[at] = key;
    }
  }
  if (t)
    traffic_free(t);
  release(c, cached_lo);
  release(c, cached_hi);
  release(c, cached_valid);
  release(c, loads);
  release(c, ordered);
  release(c, row_counts);
  release(c, other);
}
/* OPT-S1: Same-lane cross-node rail congestion repair.
 * Runs strictly inside each domain (node_owner 100% invariant, total cross-node
 * traffic per node invariant, and peak rank compute workload non-increasing).
 * Step 1 (rail_descend_perm): free intra-node local-rank permutation (column
 * permutation) that separates heavy TX/RX ranks across different lanes r % D.
 * Step 2 (rail_refine): intra-node 1-for-1 job swaps that offload the hottest
 * rail's TX (locally) or RX (by moving the remote sender's chunk to a cooler
 * lane inside its own node) without increasing global compute peak. */
typedef struct {
  int *off;          /* [n + 1]: CSR offsets for non-uniform jobs */
  int *dst;          /* [nnz]: sorted remote node ids */
  int64_t *val;      /* [nnz]: tokens sent from job j to remote node dst */
  uint64_t *job_mask;/* [n] (when num_nodes <= 64): bitmask for uniform jobs */
  int64_t *job_unit; /* [n]: > 0 if uniform single-piece send, else 0 (use CSR) */
  int nnz;
} RailRxCSR;

static inline int64_t rail_csr_get(const RailRxCSR *rx, int job, int node) {
  if (rx->job_unit) {
    int64_t u = rx->job_unit[job];
    if (u > 0)
      return ((rx->job_mask[job] >> node) & 1) ? u : 0;
  }
  int lo = rx->off[job], hi = rx->off[job + 1];
  if (hi - lo <= 8) {
    for (int e = lo; e < hi; e++) {
      int d = rx->dst[e];
      if (d == node)
        return rx->val[e];
      if (d > node)
        return 0;
    }
    return 0;
  }
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    int d = rx->dst[mid];
    if (d == node)
      return rx->val[mid];
    if (d < node)
      lo = mid + 1;
    else
      hi = mid;
  }
  return 0;
}

#if defined(__x86_64__) && defined(__GNUC__)
static __attribute__((target("avx512f"))) void
rail_accum_send_avx512(const int *parts, int off, int cap,
                       const int64_t *job_tx, const int64_t *job_unit,
                       const uint64_t *job_mask, const int *rx_off,
                       const int *rx_dst, const int64_t *rx_val,
                       int num_nodes, int64_t *srow, int64_t *rtx_out) {
  __m512i v0 = _mm512_setzero_si512();
  __m512i v1 = _mm512_setzero_si512();
  __m512i v2 = _mm512_setzero_si512();
  __m512i v3 = _mm512_setzero_si512();
  __m512i v4 = _mm512_setzero_si512();
  __m512i v5 = _mm512_setzero_si512();
  __m512i v6 = _mm512_setzero_si512();
  __m512i v7 = _mm512_setzero_si512();
  int64_t rtx = 0;
  int has_csr = 0;
  for (int i = 0; i < cap; i++) {
    int j = parts[off + i];
    int64_t tx = job_tx[j];
    if (!tx)
      continue;
    rtx += tx;
    int64_t u = job_unit[j];
    if (u > 0) {
      uint64_t m = job_mask[j];
      __m512i vu = _mm512_set1_epi64(u);
      v0 = _mm512_mask_add_epi64(v0, (__mmask8)(m), v0, vu);
      v1 = _mm512_mask_add_epi64(v1, (__mmask8)(m >> 8), v1, vu);
      v2 = _mm512_mask_add_epi64(v2, (__mmask8)(m >> 16), v2, vu);
      v3 = _mm512_mask_add_epi64(v3, (__mmask8)(m >> 24), v3, vu);
      v4 = _mm512_mask_add_epi64(v4, (__mmask8)(m >> 32), v4, vu);
      v5 = _mm512_mask_add_epi64(v5, (__mmask8)(m >> 40), v5, vu);
      v6 = _mm512_mask_add_epi64(v6, (__mmask8)(m >> 48), v6, vu);
      v7 = _mm512_mask_add_epi64(v7, (__mmask8)(m >> 56), v7, vu);
    } else {
      has_csr = 1;
    }
  }
  int64_t tmp[64];
  _mm512_storeu_si512((void *)(tmp + 0), v0);
  _mm512_storeu_si512((void *)(tmp + 8), v1);
  _mm512_storeu_si512((void *)(tmp + 16), v2);
  _mm512_storeu_si512((void *)(tmp + 24), v3);
  _mm512_storeu_si512((void *)(tmp + 32), v4);
  _mm512_storeu_si512((void *)(tmp + 40), v5);
  _mm512_storeu_si512((void *)(tmp + 48), v6);
  _mm512_storeu_si512((void *)(tmp + 56), v7);
  memcpy(srow, tmp, (size_t)num_nodes * sizeof(int64_t));
  if (has_csr) {
    for (int i = 0; i < cap; i++) {
      int j = parts[off + i];
      if (!job_tx[j] || job_unit[j] > 0)
        continue;
      for (int e = rx_off[j]; e < rx_off[j + 1]; e++)
        srow[rx_dst[e]] += rx_val[e];
    }
  }
  *rtx_out = rtx;
}
#endif

static int rail_compute_stats(const Context *c, const int *parts,
                              const uint64_t *node_refs, int64_t *job_tx,
                              RailRxCSR *rx, int64_t *rank_tx,
                              int64_t *rank_rx, int64_t *send_mat) {
  int ranks = c->ranks, D = c->domain, num_nodes = ranks / D;
  int stack_node[1024];
  int *node_of_job =
      c->n <= 1024 ? stack_node : malloc((size_t)c->n * sizeof(int));
  int64_t stack_acc[256];
  int stack_touched[256];
  uint64_t stack_seen[16];
  int nwords = (num_nodes + 63) / 64;
  int64_t *acc =
      num_nodes <= 256 ? stack_acc : calloc((size_t)num_nodes, sizeof(int64_t));
  int *touched_nodes = num_nodes <= 256
                           ? stack_touched
                           : malloc((size_t)num_nodes * sizeof(int));
  uint64_t *seen_nodes =
      nwords <= 16 ? stack_seen : calloc((size_t)nwords, sizeof(uint64_t));
  int *rx_off = malloc(((size_t)c->n + 1) * sizeof(int));
  int use_node_refs = (node_refs != NULL && nwords == 1);
  int use_unif = (nwords == 1);
  uint64_t *job_mask = use_unif ? calloc((size_t)c->n, sizeof(uint64_t)) : NULL;
  int64_t *job_unit = use_unif ? calloc((size_t)c->n, sizeof(int64_t)) : NULL;
  size_t csr_cap = use_unif ? (size_t)1024 : MAX2((size_t)1024, (size_t)c->n * 4);
  int *rx_dst = malloc(csr_cap * sizeof(int));
  int64_t *rx_val = malloc(csr_cap * sizeof(int64_t));
  if (!node_of_job || !acc || !touched_nodes || !seen_nodes || !rx_off ||
      !rx_dst || !rx_val || (use_unif && (!job_mask || !job_unit))) {
    if (node_of_job != stack_node)
      free(node_of_job);
    if (acc != stack_acc)
      free(acc);
    if (touched_nodes != stack_touched)
      free(touched_nodes);
    if (seen_nodes != stack_seen)
      free(seen_nodes);
    free(job_mask);
    free(job_unit);
    free(rx_off);
    free(rx_dst);
    free(rx_val);
    return 0;
  }
  if (num_nodes <= 256)
    memset(acc, 0, (size_t)num_nodes * sizeof(int64_t));
  if (nwords <= 16 && nwords > 1)
    memset(seen_nodes, 0, (size_t)nwords * sizeof(uint64_t));
  for (int r = 0; r < ranks; r++) {
    int node = r / D;
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    for (int i = 0; i < cap; i++)
      node_of_job[parts[off + i]] = node;
  }

  /* When node_refs is unavailable (after compute/comm refine) and consumers
   * are contiguous intervals, precompute 64-job block node bitmasks for O(L/64)
   * range-OR queries. */
  uint64_t stack_blk[1024];
  int nblk = (c->n + 63) / 64;
  uint64_t *blk_mask = NULL;
  uint64_t all_nodes_mask =
      num_nodes == 64 ? ~UINT64_C(0) : ((UINT64_C(1) << num_nodes) - 1);
  if (!use_node_refs && nwords == 1 && c->first_consumer) {
    blk_mask = nblk <= 1024 ? stack_blk : malloc((size_t)nblk * sizeof(uint64_t));
    if (blk_mask) {
      for (int b = 0; b < nblk; b++) {
        int lo = b * 64, hi = MIN2(c->n, lo + 64);
        uint64_t m = 0;
        for (int j = lo; j < hi; j++)
          m |= UINT64_C(1) << node_of_job[j];
        blk_mask[b] = m;
      }
    }
  }

  int nnz = 0;
  rx_off[0] = 0;
  for (int j = 0; j < c->n; j++) {
    int src_node = node_of_job[j];
    int64_t oe0 = c->ooff[j], oe1 = c->ooff[j + 1];
    if (use_unif && oe1 - oe0 == 1) {
      int p = c->opieces[oe0];
      int64_t len = c->plen[p];
      uint64_t mask = 0;
      if (len) {
        if (use_node_refs) {
          mask = node_refs[p] & ~(UINT64_C(1) << src_node);
        } else {
          int64_t c0 = c->coff[p], c1 = c->coff[p + 1];
          if (blk_mask && c1 > c0) {
            int lo = c->first_consumer[p];
            int hi = lo + (int)(c1 - c0);
            int b0 = (lo + 63) >> 6, b1 = hi >> 6;
            if (b0 >= b1) {
              for (int k = lo; k < hi; k++)
                mask |= UINT64_C(1) << node_of_job[k];
            } else {
              for (int k = lo; k < b0 * 64; k++)
                mask |= UINT64_C(1) << node_of_job[k];
              for (int b = b0; b < b1 && mask != all_nodes_mask; b++)
                mask |= blk_mask[b];
              if (mask != all_nodes_mask) {
                for (int k = b1 * 64; k < hi; k++)
                  mask |= UINT64_C(1) << node_of_job[k];
              }
            }
            mask &= ~(UINT64_C(1) << src_node);
          } else {
            for (int64_t e = c0; e < c1; e++) {
              int dst_node = node_of_job[consumer_at(c, p, e)];
              if (dst_node != src_node)
                mask |= UINT64_C(1) << dst_node;
            }
          }
        }
      }
      if (!mask) {
        job_tx[j] = 0;
        rx_off[j + 1] = nnz;
        continue;
      }
      int cnt = __builtin_popcountll(mask);
      job_tx[j] = (int64_t)cnt * len;
      job_mask[j] = mask;
      job_unit[j] = len;
      rx_off[j + 1] = nnz;
      continue;
    }
    int touched_cnt = 0;
    int64_t total_tx = 0;
    for (int64_t oe = oe0; oe < oe1; oe++) {
      int p = c->opieces[oe];
      int64_t len = c->plen[p];
      if (!len)
        continue;
      if (use_node_refs) {
        uint64_t mask = node_refs[p] & ~(UINT64_C(1) << src_node);
        while (mask) {
          int dst_node = __builtin_ctzll(mask);
          mask &= mask - 1;
          if (!acc[dst_node])
            touched_nodes[touched_cnt++] = dst_node;
          acc[dst_node] += len;
          total_tx += len;
        }
        continue;
      }
      int64_t c0 = c->coff[p], c1 = c->coff[p + 1];
      if (c0 == c1)
        continue;
      if (nwords == 1) {
        uint64_t mask = 0;
        if (blk_mask) {
          int lo = c->first_consumer[p];
          int hi = lo + (int)(c1 - c0);
          int b0 = (lo + 63) >> 6, b1 = hi >> 6;
          if (b0 >= b1) {
            for (int k = lo; k < hi; k++)
              mask |= UINT64_C(1) << node_of_job[k];
          } else {
            for (int k = lo; k < b0 * 64; k++)
              mask |= UINT64_C(1) << node_of_job[k];
            for (int b = b0; b < b1 && mask != all_nodes_mask; b++)
              mask |= blk_mask[b];
            if (mask != all_nodes_mask) {
              for (int k = b1 * 64; k < hi; k++)
                mask |= UINT64_C(1) << node_of_job[k];
            }
          }
          mask &= ~(UINT64_C(1) << src_node);
        } else {
          for (int64_t e = c0; e < c1; e++) {
            int dst_node = node_of_job[consumer_at(c, p, e)];
            if (dst_node != src_node)
              mask |= UINT64_C(1) << dst_node;
          }
        }
        while (mask) {
          int dst_node = __builtin_ctzll(mask);
          mask &= mask - 1;
          if (!acc[dst_node])
            touched_nodes[touched_cnt++] = dst_node;
          acc[dst_node] += len;
          total_tx += len;
        }
      } else {
        int piece_touched = 0;
        for (int64_t e = c0; e < c1; e++) {
          int dst_node = node_of_job[consumer_at(c, p, e)];
          if (dst_node != src_node) {
            uint64_t bit = UINT64_C(1) << (dst_node % 64);
            if (!(seen_nodes[dst_node / 64] & bit)) {
              seen_nodes[dst_node / 64] |= bit;
              piece_touched++;
              if (!acc[dst_node])
                touched_nodes[touched_cnt++] = dst_node;
              acc[dst_node] += len;
              total_tx += len;
            }
          }
        }
        if (piece_touched)
          memset(seen_nodes, 0, (size_t)nwords * sizeof(uint64_t));
      }
    }
    job_tx[j] = total_tx;
    if (touched_cnt > 0) {
      if ((size_t)nnz + (size_t)touched_cnt > csr_cap) {
        size_t next = csr_cap;
        while (next < (size_t)nnz + (size_t)touched_cnt)
          next *= 2;
        int *nd = realloc(rx_dst, next * sizeof(int));
        int64_t *nv = realloc(rx_val, next * sizeof(int64_t));
        if (!nd || !nv) {
          if (nd)
            rx_dst = nd;
          if (nv)
            rx_val = nv;
          if (blk_mask && blk_mask != stack_blk)
            free(blk_mask);
          if (node_of_job != stack_node)
            free(node_of_job);
          if (acc != stack_acc)
            free(acc);
          if (touched_nodes != stack_touched)
            free(touched_nodes);
          if (seen_nodes != stack_seen)
            free(seen_nodes);
          free(job_mask);
          free(job_unit);
          free(rx_off);
          free(rx_dst);
          free(rx_val);
          return 0;
        }
        rx_dst = nd;
        rx_val = nv;
        csr_cap = next;
      }
      /* Insertion sort touched_nodes so CSR rows are sorted by dst_node. */
      for (int t = 1; t < touched_cnt; t++) {
        int key = touched_nodes[t], k = t - 1;
        while (k >= 0 && touched_nodes[k] > key) {
          touched_nodes[k + 1] = touched_nodes[k];
          k--;
        }
        touched_nodes[k + 1] = key;
      }
      for (int t = 0; t < touched_cnt; t++) {
        int d = touched_nodes[t];
        rx_dst[nnz] = d;
        rx_val[nnz] = acc[d];
        acc[d] = 0;
        nnz++;
      }
    }
    rx_off[j + 1] = nnz;
  }

  memset(rank_tx, 0, (size_t)ranks * sizeof(int64_t));
  memset(rank_rx, 0, (size_t)ranks * sizeof(int64_t));
#if defined(__x86_64__) && defined(__GNUC__)
  int use_avx512_accum =
      (job_unit != NULL && num_nodes <= 64 && __builtin_cpu_supports("avx512f"))
          ? 1
          : 0;
#else
  int use_avx512_accum = 0;
#endif
  for (int r = 0; r < ranks; r++) {
    int lane = r % D;
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    int64_t *srow = send_mat + (size_t)r * num_nodes;
    int64_t rtx = 0;
#if defined(__x86_64__) && defined(__GNUC__)
    if (use_avx512_accum) {
      rail_accum_send_avx512(parts, off, cap, job_tx, job_unit, job_mask,
                             rx_off, rx_dst, rx_val, num_nodes, srow, &rtx);
    } else
#endif
    {
      for (int i = 0; i < cap; i++) {
        int j = parts[off + i];
        int64_t tx = job_tx[j];
        if (!tx)
          continue;
        rtx += tx;
        int64_t u = job_unit ? job_unit[j] : 0;
        if (u > 0) {
          uint64_t m = job_mask[j];
          while (m) {
            int d = __builtin_ctzll(m);
            m &= m - 1;
            srow[d] += u;
          }
        } else {
          for (int e = rx_off[j]; e < rx_off[j + 1]; e++)
            srow[rx_dst[e]] += rx_val[e];
        }
      }
    }
    rank_tx[r] = rtx;
    for (int d = 0; d < num_nodes; d++) {
      int64_t v = srow[d];
      if (v)
        rank_rx[d * D + lane] += v;
    }
  }
  if (blk_mask && blk_mask != stack_blk)
    free(blk_mask);
  if (node_of_job != stack_node)
    free(node_of_job);
  if (acc != stack_acc)
    free(acc);
  if (touched_nodes != stack_touched)
    free(touched_nodes);
  if (seen_nodes != stack_seen)
    free(seen_nodes);
  rx->off = rx_off;
  rx->dst = rx_dst;
  rx->val = rx_val;
  rx->job_mask = job_mask;
  rx->job_unit = job_unit;
  rx->nnz = nnz;
  return 1;
}

static void rail_objective(const int64_t *rank_tx, const int64_t *rank_rx,
                           int ranks, int64_t *peak_out,
                           long double *sq_out) {
  int64_t peak = 0;
  long double sq = 0;
  for (int r = 0; r < ranks; r++) {
    int64_t tx = rank_tx[r], rx = rank_rx[r];
    int64_t m = MAX2(tx, rx);
    if (m > peak)
      peak = m;
    sq += (long double)tx * (long double)tx + (long double)rx * (long double)rx;
  }
  *peak_out = peak;
  *sq_out = sq;
}

/* Free intra-node column permutation: swapping two local ranks l1, l2 inside
 * node u permutes all jobs on (u, l1) <-> (u, l2). This never changes compute
 * loads, node_owner, or cross-node totals; it only shifts which remote lanes
 * receive u's sends and which local lanes carry u's TX. */
static void rail_update_lane_top_lm(const int64_t *tx_l, const int64_t *rx_l,
                                    int num_nodes, int64_t *top1_val,
                                    int *top1_node, int64_t *top2_val) {
  int64_t t1 = -1, t2 = -1;
  int n1 = -1;
  for (int d = 0; d < num_nodes; d++) {
    int64_t m = MAX2(tx_l[d], rx_l[d]);
    if (m > t1) {
      t2 = t1;
      t1 = m;
      n1 = d;
    } else if (m > t2) {
      t2 = m;
    }
  }
  *top1_val = t1 < 0 ? 0 : t1;
  *top1_node = n1;
  *top2_val = t2 < 0 ? 0 : t2;
}

#if defined(__x86_64__) && defined(__GNUC__)
static __attribute__((target("avx512f,avx512dq"))) int64_t
rail_perm_eval_avx512(const int64_t *s1, const int64_t *s2,
                      const int64_t *txl1, const int64_t *rxl1,
                      const int64_t *txl2, const int64_t *rxl2,
                      int num_nodes, int u, int64_t init_peak,
                      int64_t best_peak, int fast_sq64,
                      __int128 *sq_delta_half_out) {
  __m512i vmax = _mm512_set1_epi64(init_peak);
  __m512i vbest = _mm512_set1_epi64(best_peak);
  __m512i vsq = _mm512_setzero_si512();
  int d = 0;
  for (; d + 8 <= num_nodes; d += 8) {
    __m512i vs1 = _mm512_loadu_si512((const void *)(s1 + d));
    __m512i vs2 = _mm512_loadu_si512((const void *)(s2 + d));
    __m512i vdiff = _mm512_sub_epi64(vs1, vs2);
    __m512i vorx1 = _mm512_loadu_si512((const void *)(rxl1 + d));
    __m512i vorx2 = _mm512_loadu_si512((const void *)(rxl2 + d));
    __m512i vrx1 = _mm512_sub_epi64(vorx1, vdiff);
    __m512i vrx2 = _mm512_add_epi64(vorx2, vdiff);
    __m512i vtx1 = _mm512_loadu_si512((const void *)(txl1 + d));
    __m512i vtx2 = _mm512_loadu_si512((const void *)(txl2 + d));
    __m512i vm = _mm512_max_epi64(_mm512_max_epi64(vtx1, vrx1),
                                  _mm512_max_epi64(vtx2, vrx2));
    if (u >= d && u < d + 8) {
      __mmask8 keep = (__mmask8)(~(1u << (u - d)));
      vmax = _mm512_mask_max_epi64(vmax, keep, vmax, vm);
    } else {
      vmax = _mm512_max_epi64(vmax, vm);
    }
    if (_mm512_cmpgt_epi64_mask(vmax, vbest))
      return best_peak + 1;
    if (fast_sq64) {
      __m512i vterm = _mm512_add_epi64(vdiff, _mm512_sub_epi64(vorx2, vorx1));
      vsq = _mm512_add_epi64(vsq, _mm512_mullo_epi64(vdiff, vterm));
    }
  }
  int64_t cand_peak = _mm512_reduce_max_epi64(vmax);
  __int128 sq_half = fast_sq64 ? (__int128)_mm512_reduce_add_epi64(vsq) : 0;
  for (; d < num_nodes; d++) {
    if (d == u)
      continue;
    int64_t diff = s1[d] - s2[d];
    int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
    int64_t rx1 = old_rx1 - diff, rx2 = old_rx2 + diff;
    int64_t m = MAX2(MAX2(txl1[d], rx1), MAX2(txl2[d], rx2));
    if (m > cand_peak) {
      cand_peak = m;
      if (cand_peak > best_peak)
        return best_peak + 1;
    }
    if (fast_sq64 && diff)
      sq_half += (__int128)diff * ((__int128)diff + old_rx2 - old_rx1);
  }
  if (!fast_sq64) {
    for (int i = 0; i < num_nodes; i++) {
      int64_t diff = s1[i] - s2[i];
      if (diff)
        sq_half += (__int128)diff * ((__int128)diff + rxl2[i] - rxl1[i]);
    }
  }
  *sq_delta_half_out = sq_half;
  return cand_peak;
}
#endif

static void rail_descend_perm(Context *c, int *parts, const int64_t *job_tx,
                              const RailRxCSR *rx, int64_t *rank_tx,
                              int64_t *rank_rx, int64_t *send_mat) {
  (void)job_tx;
  (void)rx;
  int ranks = c->ranks, D = c->domain, num_nodes = ranks / D;
  if (D < 2 || num_nodes < 2)
    return;
#if defined(__x86_64__) && defined(__GNUC__)
  int has_avx512 =
      (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"))
          ? 1
          : 0;
#else
  int has_avx512 = 0;
#endif
  int max_node_n = c->n / num_nodes + 1;
  int *node_buf = alloc(c, (size_t)max_node_n, sizeof(int));
  int *old_offs = alloc(c, (size_t)D, sizeof(int));
  int *old_caps = alloc(c, (size_t)D, sizeof(int));
  int64_t cur_peak = 0;
  long double cur_sq = 0;
  rail_objective(rank_tx, rank_rx, ranks, &cur_peak, &cur_sq);
  int64_t lane_top1[64], lane_top2[64];
  int lane_top1_node[64];
  __uint128_t cur_sq128 = 0;
  int use_fast = (D <= 64);
  int64_t *tmp_rx = use_fast ? NULL : alloc(c, (size_t)ranks, sizeof(int64_t));
  int64_t *tx_lane =
      use_fast ? alloc(c, (size_t)D * (size_t)num_nodes, sizeof(int64_t)) : NULL;
  int64_t *rx_lane =
      use_fast ? alloc(c, (size_t)D * (size_t)num_nodes, sizeof(int64_t)) : NULL;
  if (use_fast) {
    for (int l = 0; l < D; l++) {
      int64_t *txl = tx_lane + (size_t)l * num_nodes;
      int64_t *rxl = rx_lane + (size_t)l * num_nodes;
      for (int d = 0; d < num_nodes; d++) {
        int r = d * D + l;
        int64_t tx = rank_tx[r], rxi = rank_rx[r];
        txl[d] = tx;
        rxl[d] = rxi;
        cur_sq128 += (__uint128_t)(uint64_t)tx * (uint64_t)tx +
                     (__uint128_t)(uint64_t)rxi * (uint64_t)rxi;
      }
      rail_update_lane_top_lm(txl, rxl, num_nodes, &lane_top1[l],
                              &lane_top1_node[l], &lane_top2[l]);
    }
  }

  for (int pass = 0; pass < 4; pass++) {
    int improved_any = 0;
    for (int u = 0; u < num_nodes; u++) {
      int base = u * D;
      int best_l1 = -1, best_l2 = -1;
      int64_t best_peak = cur_peak;
      long double best_sq = cur_sq;
      __uint128_t best_sq128 = cur_sq128;
      for (int l1 = 0; l1 < D; l1++) {
        int r1 = base + l1;
        const int64_t *s1 = send_mat + (size_t)r1 * num_nodes;
        const int64_t *txl1 = use_fast ? tx_lane + (size_t)l1 * num_nodes : NULL;
        const int64_t *rxl1 = use_fast ? rx_lane + (size_t)l1 * num_nodes : NULL;
        int64_t tx_r1 = rank_tx[r1];
        for (int l2 = l1 + 1; l2 < D; l2++) {
          int r2 = base + l2;
          const int64_t *s2 = send_mat + (size_t)r2 * num_nodes;
          if (use_fast) {
            int64_t cand_peak = 0;
            for (int l = 0; l < D; l++) {
              if (l != l1 && l != l2 && lane_top1[l] > cand_peak)
                cand_peak = lane_top1[l];
            }
            if (cand_peak > best_peak)
              continue;
            const int64_t *txl2 = tx_lane + (size_t)l2 * num_nodes;
            const int64_t *rxl2 = rx_lane + (size_t)l2 * num_nodes;
            int64_t tx_r2 = rank_tx[r2];
            /* Handle d == u outside the loop (s1[u] == s2[u] == 0). */
            int64_t mu1 = MAX2(tx_r2, rxl1[u]);
            int64_t mu2 = MAX2(tx_r1, rxl2[u]);
            int64_t mu = MAX2(mu1, mu2);
            if (mu > cand_peak) {
              cand_peak = mu;
              if (cand_peak > best_peak)
                continue;
            }
            __int128 sq_delta_half = 0;
            int pruned = 0;
#if defined(__x86_64__) && defined(__GNUC__)
            if (has_avx512 && num_nodes >= 8) {
              int fast_sq64 = (cur_peak < (INT64_C(1) << 27) && num_nodes <= 128);
              cand_peak = rail_perm_eval_avx512(s1, s2, txl1, rxl1, txl2, rxl2,
                                                num_nodes, u, cand_peak,
                                                best_peak, fast_sq64,
                                                &sq_delta_half);
              if (cand_peak > best_peak)
                pruned = 1;
            } else
#endif
            for (int d = 0; d < num_nodes; d++) {
              if (d == u)
                continue;
              int64_t diff = s1[d] - s2[d];
              int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
              int64_t rx1 = old_rx1 - diff, rx2 = old_rx2 + diff;
              int64_t m1 = MAX2(txl1[d], rx1), m2 = MAX2(txl2[d], rx2);
              int64_t m = MAX2(m1, m2);
              if (m > cand_peak) {
                cand_peak = m;
                if (cand_peak > best_peak) {
                  pruned = 1;
                  break;
                }
              }
              if (diff)
                sq_delta_half +=
                    (__int128)diff * ((__int128)diff + old_rx2 - old_rx1);
            }
            if (!pruned) {
              __uint128_t cand_sq128 =
                  (__uint128_t)((__int128)cur_sq128 + (sq_delta_half << 1));
              long double cand_sq = (long double)cand_sq128;
              if (cand_peak < best_peak ||
                  (cand_peak == best_peak && cand_sq < best_sq - 1e-6L)) {
                best_peak = cand_peak;
                best_sq = cand_sq;
                best_sq128 = cand_sq128;
                best_l1 = l1;
                best_l2 = l2;
              }
            }
            continue;
          }
          /* Swapping columns l1 <-> l2 on node u swaps rank_tx[r1] <-> rank_tx[r2],
           * and for every remote node d, shifts s1[d] from (d, l1) to (d, l2)
           * and s2[d] from (d, l2) to (d, l1). */
          memcpy(tmp_rx, rank_rx, (size_t)ranks * sizeof(int64_t));
          for (int d = 0; d < num_nodes; d++) {
            int64_t diff = s1[d] - s2[d];
            if (diff) {
              tmp_rx[d * D + l1] -= diff;
              tmp_rx[d * D + l2] += diff;
            }
          }
          int64_t cand_peak = 0;
          long double cand_sq = 0;
          for (int r = 0; r < ranks; r++) {
            int64_t tx = (r == r1) ? rank_tx[r2] : (r == r2) ? rank_tx[r1] : rank_tx[r];
            int64_t rx = tmp_rx[r];
            int64_t m = MAX2(tx, rx);
            if (m > cand_peak)
              cand_peak = m;
            cand_sq += (long double)tx * (long double)tx + (long double)rx * (long double)rx;
          }
          if (cand_peak < best_peak ||
              (cand_peak == best_peak && cand_sq < best_sq - 1e-6L)) {
            best_peak = cand_peak;
            best_sq = cand_sq;
            best_l1 = l1;
            best_l2 = l2;
          }
        }
      }
      if (best_l1 >= 0) {
        int r1 = base + best_l1, r2 = base + best_l2;
        /* Commit column swap on node u. */
        if (c->rank_caps[r1] == c->rank_caps[r2]) {
          int off1 = c->rank_offs[r1], off2 = c->rank_offs[r2],
              cap = c->rank_caps[r1];
          for (int i = 0; i < cap; i++) {
            int tmp = parts[off1 + i];
            parts[off1 + i] = parts[off2 + i];
            parts[off2 + i] = tmp;
          }
        } else {
          int node_start = c->rank_offs[base];
          int node_n = 0;
          for (int l = 0; l < D; l++) {
            old_offs[l] = c->rank_offs[base + l] - node_start;
            old_caps[l] = c->rank_caps[base + l];
            node_n += old_caps[l];
          }
          memcpy(node_buf, parts + node_start, (size_t)node_n * sizeof(int));
          int tc = c->rank_caps[r1];
          c->rank_caps[r1] = c->rank_caps[r2];
          c->rank_caps[r2] = tc;
          int cur_off = node_start;
          for (int l = 0; l < D; l++) {
            int src_l = (l == best_l1) ? best_l2 : (l == best_l2) ? best_l1 : l;
            c->rank_offs[base + l] = cur_off;
            if (old_caps[src_l])
              memcpy(parts + cur_off, node_buf + old_offs[src_l],
                     (size_t)old_caps[src_l] * sizeof(int));
            cur_off += old_caps[src_l];
          }
        }
        int64_t ttx = rank_tx[r1];
        rank_tx[r1] = rank_tx[r2];
        rank_tx[r2] = ttx;
        int64_t *s1 = send_mat + (size_t)r1 * num_nodes;
        int64_t *s2 = send_mat + (size_t)r2 * num_nodes;
        if (use_fast) {
          int64_t *txl1 = tx_lane + (size_t)best_l1 * num_nodes;
          int64_t *txl2 = tx_lane + (size_t)best_l2 * num_nodes;
          int64_t *rxl1 = rx_lane + (size_t)best_l1 * num_nodes;
          int64_t *rxl2 = rx_lane + (size_t)best_l2 * num_nodes;
          txl1[u] = rank_tx[r1];
          txl2[u] = rank_tx[r2];
          for (int d = 0; d < num_nodes; d++) {
            int64_t diff = s1[d] - s2[d];
            if (diff) {
              rank_rx[d * D + best_l1] -= diff;
              rank_rx[d * D + best_l2] += diff;
              rxl1[d] -= diff;
              rxl2[d] += diff;
            }
            int64_t ts = s1[d];
            s1[d] = s2[d];
            s2[d] = ts;
          }
          rail_update_lane_top_lm(txl1, rxl1, num_nodes, &lane_top1[best_l1],
                                  &lane_top1_node[best_l1], &lane_top2[best_l1]);
          rail_update_lane_top_lm(txl2, rxl2, num_nodes, &lane_top1[best_l2],
                                  &lane_top1_node[best_l2], &lane_top2[best_l2]);
          cur_sq128 = best_sq128;
        } else {
          for (int d = 0; d < num_nodes; d++) {
            int64_t diff = s1[d] - s2[d];
            if (diff) {
              rank_rx[d * D + best_l1] -= diff;
              rank_rx[d * D + best_l2] += diff;
            }
            int64_t ts = s1[d];
            s1[d] = s2[d];
            s2[d] = ts;
          }
        }
        cur_peak = best_peak;
        cur_sq = best_sq;
        improved_any = 1;
      }
    }
    if (!improved_any)
      break;
  }
  release(c, rx_lane);
  release(c, tx_lane);
  release(c, old_caps);
  release(c, old_offs);
  release(c, node_buf);
  release(c, tmp_rx);
}

/* Helper: update lane top-1 / top-2 peak trackers for lane l. */
static void rail_update_lane_top(const int64_t *rank_tx, const int64_t *rank_rx,
                                 int D, int num_nodes, int l,
                                 int64_t *top1_val, int *top1_node,
                                 int64_t *top2_val) {
  int64_t t1 = -1, t2 = -1;
  int n1 = -1;
  for (int d = 0; d < num_nodes; d++) {
    int r = d * D + l;
    int64_t m = MAX2(rank_tx[r], rank_rx[r]);
    if (m > t1) {
      t2 = t1;
      t1 = m;
      n1 = d;
    } else if (m > t2) {
      t2 = m;
    }
  }
  top1_val[l] = t1 < 0 ? 0 : t1;
  top1_node[l] = n1;
  top2_val[l] = t2 < 0 ? 0 : t2;
}

#if defined(__x86_64__) && defined(__GNUC__)
static __attribute__((target("avx512f,avx512dq"))) int64_t
rail_swap_unif_avx512(uint64_t only1, uint64_t only2, uint64_t both,
                      int64_t u1, int64_t u2, const int64_t *txl1,
                      const int64_t *rxl1, const int64_t *txl2,
                      const int64_t *rxl2, int num_nodes, int64_t init_peak,
                      int64_t best_peak, int64_t *sq64_out) {
  uint64_t active = only1 | only2 | both;
  if (!active) {
    *sq64_out = 0;
    return init_peak;
  }
  __m512i vmax = _mm512_set1_epi64(init_peak);
  __m512i vbest = _mm512_set1_epi64(best_peak);
  __m512i vsq = _mm512_setzero_si512();
  __m512i vu1 = _mm512_set1_epi64(u1);
  __m512i vmu2 = _mm512_set1_epi64(-u2);
  __m512i vdb = _mm512_set1_epi64(u1 - u2);
  int nblocks = (num_nodes + 7) >> 3;
  for (int blk = 0; blk < nblocks; blk++) {
    int sh = blk << 3;
    unsigned char am = (unsigned char)(active >> sh);
    if (!am)
      continue;
    __mmask8 km1 = (__mmask8)(only1 >> sh);
    __mmask8 km2 = (__mmask8)(only2 >> sh);
    __mmask8 kmb = (__mmask8)(both >> sh);
    __mmask8 km = (__mmask8)am;
    __m512i vdiff = _mm512_maskz_mov_epi64(km1, vu1);
    if (km2)
      vdiff = _mm512_mask_mov_epi64(vdiff, km2, vmu2);
    if (kmb)
      vdiff = _mm512_mask_mov_epi64(vdiff, kmb, vdb);
    int d = sh;
    __m512i vorx1 = _mm512_maskz_loadu_epi64(km, rxl1 + d);
    __m512i vorx2 = _mm512_maskz_loadu_epi64(km, rxl2 + d);
    __m512i vtx1 = _mm512_maskz_loadu_epi64(km, txl1 + d);
    __m512i vtx2 = _mm512_maskz_loadu_epi64(km, txl2 + d);
    __m512i vrx1 = _mm512_sub_epi64(vorx1, vdiff);
    __m512i vrx2 = _mm512_add_epi64(vorx2, vdiff);
    __m512i vm = _mm512_max_epi64(_mm512_max_epi64(vtx1, vrx1),
                                  _mm512_max_epi64(vtx2, vrx2));
    vmax = _mm512_mask_max_epi64(vmax, km, vmax, vm);
    if (_mm512_cmpgt_epi64_mask(vmax, vbest))
      return best_peak + 1;
    __m512i vterm = _mm512_add_epi64(vdiff, _mm512_sub_epi64(vorx2, vorx1));
    vsq = _mm512_mask_add_epi64(vsq, km, vsq, _mm512_mullo_epi64(vdiff, vterm));
  }
  *sq64_out = _mm512_reduce_add_epi64(vsq);
  return _mm512_reduce_max_epi64(vmax);
}
#endif

/* Intra-node 1-for-1 job swap repair for rail TX/RX congestion.
 * Uses sparse RailRxCSR + per-rank lazy weight-sorted binary-search pruning +
 * O(|T|) incremental peak/square evaluation + send_mat O(1) rank filtering.
 * Never changes node_owner, never increases global compute peak. */
static void rail_refine_swaps(Context *c, int *parts, const int64_t *job_tx,
                              const RailRxCSR *rx, int64_t *rank_tx,
                              int64_t *rank_rx, int64_t *send_mat) {
  int ranks = c->ranks, D = c->domain, num_nodes = ranks / D;
  if (D < 2 || num_nodes < 2 || c->n < 2)
    return;
  double *loads = alloc(c, (size_t)ranks, sizeof(double));
  Pair *ordered = alloc(c, (size_t)c->n, sizeof(Pair));
  unsigned char *ord_ready = alloc(c, (size_t)ranks, sizeof(unsigned char));
  double peak_load = 0;
  int max_cap = 0;
  for (int r = 0; r < ranks; r++) {
    double s = 0;
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    if (cap > max_cap)
      max_cap = cap;
    for (int i = 0; i < cap; i++)
      s += c->w[parts[off + i]];
    loads[r] = s;
    if (s > peak_load)
      peak_load = s;
  }
  int *cand_i = alloc(c, (size_t)MAX2(1, max_cap), sizeof(int));
  int *cand_j1 = alloc(c, (size_t)MAX2(1, max_cap), sizeof(int));
  int64_t *cand_rx1 = alloc(c, (size_t)MAX2(1, max_cap), sizeof(int64_t));

  int64_t cur_peak = 0;
  long double cur_sq = 0;
  rail_objective(rank_tx, rank_rx, ranks, &cur_peak, &cur_sq);
  int64_t lane_top1[64], lane_top2[64];
  int lane_top1_node[64];
  __uint128_t cur_sq128 = 0;
  int use_fast = (D <= 64);
#if defined(__x86_64__) && defined(__GNUC__)
  int has_avx512 =
      (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"))
          ? 1
          : 0;
#else
  int has_avx512 = 0;
#endif
  int64_t *tmp_rx = use_fast ? NULL : alloc(c, (size_t)ranks, sizeof(int64_t));
  int64_t *tx_lane =
      use_fast ? alloc(c, (size_t)D * (size_t)num_nodes, sizeof(int64_t)) : NULL;
  int64_t *rx_lane =
      use_fast ? alloc(c, (size_t)D * (size_t)num_nodes, sizeof(int64_t)) : NULL;
  if (use_fast) {
    for (int l = 0; l < D; l++) {
      int64_t *txl = tx_lane + (size_t)l * num_nodes;
      int64_t *rxl = rx_lane + (size_t)l * num_nodes;
      for (int d = 0; d < num_nodes; d++) {
        int r = d * D + l;
        int64_t tx = rank_tx[r], rxi = rank_rx[r];
        txl[d] = tx;
        rxl[d] = rxi;
        cur_sq128 += (__uint128_t)(uint64_t)tx * (uint64_t)tx +
                     (__uint128_t)(uint64_t)rxi * (uint64_t)rxi;
      }
      rail_update_lane_top_lm(txl, rxl, num_nodes, &lane_top1[l],
                              &lane_top1_node[l], &lane_top2[l]);
    }
  }
  int max_steps = MIN2(c->rounds, 32);

  for (int step = 0; step < max_steps; step++) {
    /* Identify hottest rank (by max(tx, rx)). */
    int hot = 0;
    int64_t hot_val = MAX2(rank_tx[0], rank_rx[0]);
    for (int r = 1; r < ranks; r++) {
      int64_t v = MAX2(rank_tx[r], rank_rx[r]);
      if (v > hot_val) {
        hot_val = v;
        hot = r;
      }
    }
    if (hot_val == 0)
      break;
    int hot_is_tx = (rank_tx[hot] >= rank_rx[hot]);
    int hot_node = hot / D, hot_lane = hot % D;

    int best_r1 = -1, best_r2 = -1, best_i = -1, best_k = -1;
    int64_t best_peak = cur_peak;
    long double best_sq = cur_sq;
    __uint128_t best_sq128 = cur_sq128;

    int u_start = hot_is_tx ? hot_node : 0;
    int u_end = hot_is_tx ? hot_node + 1 : num_nodes;
    for (int u = u_start; u < u_end; u++) {
      if (!hot_is_tx && u == hot_node)
        continue;
      int r1 = u * D + hot_lane;
      int off1 = c->rank_offs[r1], cap1 = c->rank_caps[r1];
      if (!cap1)
        continue;
      if (!hot_is_tx && send_mat[(size_t)r1 * num_nodes + hot_node] == 0)
        continue;
      /* Pre-filter candidate jobs j1 on r1 once across all l2. */
      int ncand = 0;
      if (hot_is_tx) {
        for (int i = 0; i < cap1; i++) {
          int j1 = parts[off1 + i];
          if (job_tx[j1] != 0) {
            cand_i[ncand] = i;
            cand_j1[ncand] = j1;
            cand_rx1[ncand] = 0;
            ncand++;
          }
        }
      } else {
        for (int i = 0; i < cap1; i++) {
          int j1 = parts[off1 + i];
          if (!job_tx[j1])
            continue;
          int64_t r1h = rail_csr_get(rx, j1, hot_node);
          if (r1h != 0) {
            cand_i[ncand] = i;
            cand_j1[ncand] = j1;
            cand_rx1[ncand] = r1h;
            ncand++;
          }
        }
      }
      if (!ncand)
        continue;
      double slack1 = peak_load - loads[r1];
      for (int l2 = 0; l2 < D; l2++) {
        if (l2 == hot_lane)
          continue;
        int64_t other_peak = 0;
        if (use_fast) {
          for (int l = 0; l < D; l++) {
            if (l != hot_lane && l != l2 && lane_top1[l] > other_peak)
              other_peak = lane_top1[l];
          }
          if (other_peak > best_peak)
            continue;
        }
        int r2 = u * D + l2;
        int off2 = c->rank_offs[r2], cap2 = c->rank_caps[r2];
        if (!cap2)
          continue;
        if (!ord_ready[r2]) {
          Pair *ord2_w = ordered + off2;
          for (int k = 0; k < cap2; k++)
            ord2_w[k] = (Pair){c->w[parts[off2 + k]], k};
          if (cap2 > 1)
            pair_sort(ord2_w, cap2);
          ord_ready[r2] = 1;
        }
        double slack2 = peak_load - loads[r2];
        const Pair *ord2 = ordered + off2;
        int t1_n1 = use_fast ? lane_top1_node[hot_lane] : -1;
        int t1_n2 = use_fast ? lane_top1_node[l2] : -1;
        const int64_t *txl1 = use_fast ? tx_lane + (size_t)hot_lane * num_nodes : NULL;
        const int64_t *rxl1 = use_fast ? rx_lane + (size_t)hot_lane * num_nodes : NULL;
        const int64_t *txl2 = use_fast ? tx_lane + (size_t)l2 * num_nodes : NULL;
        const int64_t *rxl2 = use_fast ? rx_lane + (size_t)l2 * num_nodes : NULL;
        int r2_has_hot =
            (!hot_is_tx && send_mat[(size_t)r2 * num_nodes + hot_node] != 0);
        int hot_r2 = hot_node * D + l2;

        for (int ci = 0; ci < ncand; ci++) {
          int i = cand_i[ci];
          int j1 = cand_j1[ci];
          int64_t rx1_hot = cand_rx1[ci];
          double w1 = c->w[j1];
          /* Binary-search feasible weight window [w_lo, w_hi] in ord2:
           * loads[r1] - (w1 - w2) <= peak_load => w2 <= w1 + slack1
           * loads[r2] + (w1 - w2) <= peak_load => w2 >= w1 - slack2 */
          double w_lo = w1 - slack2;
          double w_hi = w1 + slack1;
          /* Allow tiny FP tolerance on binary search bounds; exact check follows. */
          int lo = 0, hi = cap2;
          while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (ord2[mid].v < w_lo - 1e-9 * (1.0 + fabs(w_lo)))
              lo = mid + 1;
            else
              hi = mid;
          }
          int e1_begin = rx->off[j1], e1_end = rx->off[j1 + 1];
          for (int p2 = lo; p2 < cap2; p2++) {
            double w2 = ord2[p2].v;
            if (w2 > w_hi + 1e-9 * (1.0 + fabs(w_hi)))
              break;
            int k = ord2[p2].id;
            int j2 = parts[off2 + k];
            double delta_w = w1 - w2;
            if (loads[r1] - delta_w > peak_load ||
                loads[r2] + delta_w > peak_load)
              continue;
            int64_t tx_diff = job_tx[j1] - job_tx[j2];
            if (hot_is_tx && tx_diff <= 0)
              continue;
            int64_t rx2_hot = 0;
            if (!hot_is_tx) {
              if (r2_has_hot && job_tx[j2])
                rx2_hot = rail_csr_get(rx, j2, hot_node);
              if (rx1_hot <= rx2_hot)
                continue;
            }

            int e2_begin = rx->off[j2], e2_end = rx->off[j2 + 1];
            if (use_fast) {
              int64_t ntx1 = rank_tx[r1] - tx_diff;
              int64_t ntx2 = rank_tx[r2] + tx_diff;
              int64_t cand_peak = other_peak;
              if (ntx1 > cand_peak)
                cand_peak = ntx1;
              if (ntx2 > cand_peak)
                cand_peak = ntx2;
              if (cand_peak > best_peak)
                continue;
              /* O(1) early check on hot_node RX before CSR merge-walk. */
              if (!hot_is_tx) {
                int64_t d_hot = rx1_hot - rx2_hot;
                int64_t h1 = MAX2(rank_tx[hot], rank_rx[hot] - d_hot);
                int64_t h2 = MAX2(rank_tx[hot_r2], rank_rx[hot_r2] + d_hot);
                if (h1 > best_peak || h2 > best_peak)
                  continue;
              }
              /* Also check untouched RX at node u (since tx at u changed). */
              if (rank_rx[r1] > cand_peak)
                cand_peak = rank_rx[r1];
              if (rank_rx[r2] > cand_peak)
                cand_peak = rank_rx[r2];
              if (cand_peak > best_peak)
                continue;
              __int128 sq_delta_half = 0;
              if (tx_diff) {
                sq_delta_half +=
                    (__int128)tx_diff *
                    ((__int128)tx_diff + rank_tx[r2] - rank_tx[r1]);
              }
              /* Merge-walk sparse sends of j1 and j2.
               * Fast path: both j1 and j2 are uniform single-piece bitmasks
               * (or zero-send). When u1 == u2, common nodes cancel completely! */
              int pruned = 0;
              int hit_t1_1 = (u == t1_n1);
              int hit_t1_2 = (u == t1_n2);
              int64_t u1 = rx->job_unit ? rx->job_unit[j1] : 0;
              int64_t u2 = rx->job_unit ? rx->job_unit[j2] : 0;
              int is_unif1 = (u1 > 0 || e1_begin == e1_end);
              int is_unif2 = (u2 > 0 || e2_begin == e2_end);
              if (is_unif1 && is_unif2) {
                uint64_t m1 = u1 > 0 ? rx->job_mask[j1] : 0;
                uint64_t m2 = u2 > 0 ? rx->job_mask[j2] : 0;
                uint64_t only1 = m1 & ~m2;
                uint64_t only2 = m2 & ~m1;
                uint64_t both = (u1 != u2) ? (m1 & m2) : 0;
                uint64_t active = only1 | only2 | both;
                if (t1_n1 >= 0 && ((active >> t1_n1) & 1))
                  hit_t1_1 = 1;
                if (t1_n2 >= 0 && ((active >> t1_n2) & 1))
                  hit_t1_2 = 1;
                int fast64 = (cur_peak < (INT64_C(1) << 27));
#if defined(__x86_64__) && defined(__GNUC__)
                if (has_avx512 && fast64 && num_nodes <= 64) {
                  int64_t sq64 = 0;
                  cand_peak = rail_swap_unif_avx512(
                      only1, only2, both, u1, u2, txl1, rxl1, txl2, rxl2,
                      num_nodes, cand_peak, best_peak, &sq64);
                  if (cand_peak > best_peak)
                    pruned = 1;
                  else
                    sq_delta_half += (__int128)sq64;
                } else
#endif
                {
                  int64_t sq64 = 0;
                  while (only1) {
                    int d = __builtin_ctzll(only1);
                    only1 &= only1 - 1;
                    int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
                    int64_t nrx1 = old_rx1 - u1, nrx2 = old_rx2 + u1;
                    int64_t m = MAX2(MAX2(txl1[d], nrx1), MAX2(txl2[d], nrx2));
                    if (m > cand_peak) {
                      cand_peak = m;
                      if (cand_peak > best_peak) {
                        pruned = 1;
                        break;
                      }
                    }
                    if (fast64)
                      sq64 += u1 * (u1 + old_rx2 - old_rx1);
                    else
                      sq_delta_half +=
                          (__int128)u1 * ((__int128)u1 + old_rx2 - old_rx1);
                  }
                  if (!pruned) {
                    while (only2) {
                      int d = __builtin_ctzll(only2);
                      only2 &= only2 - 1;
                      int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
                      int64_t nrx1 = old_rx1 + u2, nrx2 = old_rx2 - u2;
                      int64_t m = MAX2(MAX2(txl1[d], nrx1), MAX2(txl2[d], nrx2));
                      if (m > cand_peak) {
                        cand_peak = m;
                        if (cand_peak > best_peak) {
                          pruned = 1;
                          break;
                        }
                      }
                      if (fast64)
                        sq64 += (-u2) * ((-u2) + old_rx2 - old_rx1);
                      else
                        sq_delta_half +=
                            (__int128)(-u2) * ((__int128)(-u2) + old_rx2 - old_rx1);
                    }
                  }
                  if (!pruned && both) {
                    int64_t diff = u1 - u2;
                    while (both) {
                      int d = __builtin_ctzll(both);
                      both &= both - 1;
                      int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
                      int64_t nrx1 = old_rx1 - diff, nrx2 = old_rx2 + diff;
                      int64_t m = MAX2(MAX2(txl1[d], nrx1), MAX2(txl2[d], nrx2));
                      if (m > cand_peak) {
                        cand_peak = m;
                        if (cand_peak > best_peak) {
                          pruned = 1;
                          break;
                        }
                      }
                      if (fast64)
                        sq64 += diff * (diff + old_rx2 - old_rx1);
                      else
                        sq_delta_half +=
                            (__int128)diff * ((__int128)diff + old_rx2 - old_rx1);
                    }
                  }
                  if (fast64)
                    sq_delta_half += (__int128)sq64;
                }
              } else {
                int tmp_d1[64], tmp_d2[64];
                int64_t tmp_v1[64], tmp_v2[64];
                const int *d1_arr = rx->dst + e1_begin;
                const int64_t *v1_arr = rx->val + e1_begin;
                int n1 = e1_end - e1_begin;
                if (u1 > 0) {
                  uint64_t m = rx->job_mask[j1];
                  n1 = 0;
                  while (m) {
                    tmp_d1[n1] = __builtin_ctzll(m);
                    tmp_v1[n1] = u1;
                    m &= m - 1;
                    n1++;
                  }
                  d1_arr = tmp_d1;
                  v1_arr = tmp_v1;
                }
                const int *d2_arr = rx->dst + e2_begin;
                const int64_t *v2_arr = rx->val + e2_begin;
                int n2 = e2_end - e2_begin;
                if (u2 > 0) {
                  uint64_t m = rx->job_mask[j2];
                  n2 = 0;
                  while (m) {
                    tmp_d2[n2] = __builtin_ctzll(m);
                    tmp_v2[n2] = u2;
                    m &= m - 1;
                    n2++;
                  }
                  d2_arr = tmp_d2;
                  v2_arr = tmp_v2;
                }
                int p1 = 0, q2 = 0;
                while (p1 < n1 && q2 < n2) {
                  int d1 = d1_arr[p1], d2 = d2_arr[q2];
                  int d;
                  int64_t diff;
                  if (d1 < d2) {
                    d = d1;
                    diff = v1_arr[p1++];
                  } else if (d2 < d1) {
                    d = d2;
                    diff = -v2_arr[q2++];
                  } else {
                    d = d1;
                    diff = v1_arr[p1++] - v2_arr[q2++];
                    if (!diff)
                      continue;
                  }
                  if (d == t1_n1)
                    hit_t1_1 = 1;
                  if (d == t1_n2)
                    hit_t1_2 = 1;
                  int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
                  int64_t nrx1 = old_rx1 - diff, nrx2 = old_rx2 + diff;
                  int64_t m = MAX2(MAX2(txl1[d], nrx1), MAX2(txl2[d], nrx2));
                  if (m > cand_peak) {
                    cand_peak = m;
                    if (cand_peak > best_peak) {
                      pruned = 1;
                      break;
                    }
                  }
                  sq_delta_half +=
                      (__int128)diff * ((__int128)diff + old_rx2 - old_rx1);
                }
                if (!pruned) {
                  while (p1 < n1) {
                    int d = d1_arr[p1];
                    int64_t diff = v1_arr[p1++];
                    if (d == t1_n1)
                      hit_t1_1 = 1;
                    if (d == t1_n2)
                      hit_t1_2 = 1;
                    int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
                    int64_t nrx1 = old_rx1 - diff, nrx2 = old_rx2 + diff;
                    int64_t m = MAX2(MAX2(txl1[d], nrx1), MAX2(txl2[d], nrx2));
                    if (m > cand_peak) {
                      cand_peak = m;
                      if (cand_peak > best_peak) {
                        pruned = 1;
                        break;
                      }
                    }
                    sq_delta_half +=
                        (__int128)diff * ((__int128)diff + old_rx2 - old_rx1);
                  }
                }
                if (!pruned) {
                  while (q2 < n2) {
                    int d = d2_arr[q2];
                    int64_t diff = -v2_arr[q2++];
                    if (d == t1_n1)
                      hit_t1_1 = 1;
                    if (d == t1_n2)
                      hit_t1_2 = 1;
                    int64_t old_rx1 = rxl1[d], old_rx2 = rxl2[d];
                    int64_t nrx1 = old_rx1 - diff, nrx2 = old_rx2 + diff;
                    int64_t m = MAX2(MAX2(txl1[d], nrx1), MAX2(txl2[d], nrx2));
                    if (m > cand_peak) {
                      cand_peak = m;
                      if (cand_peak > best_peak) {
                        pruned = 1;
                        break;
                      }
                    }
                    sq_delta_half +=
                        (__int128)diff * ((__int128)diff + old_rx2 - old_rx1);
                  }
                }
              }
              if (pruned)
                continue;
              /* Account for untouched nodes on hot_lane and l2 using top1/top2. */
              int64_t rest1 = hit_t1_1 ? lane_top2[hot_lane] : lane_top1[hot_lane];
              int64_t rest2 = hit_t1_2 ? lane_top2[l2] : lane_top1[l2];
              if (rest1 > cand_peak)
                cand_peak = rest1;
              if (rest2 > cand_peak)
                cand_peak = rest2;
              if (cand_peak > best_peak)
                continue;
              __uint128_t cand_sq128 =
                  (__uint128_t)((__int128)cur_sq128 + (sq_delta_half << 1));
              long double cand_sq = (long double)cand_sq128;
              if (cand_peak < best_peak ||
                  (cand_peak == best_peak && cand_sq < best_sq - 1e-6L)) {
                best_peak = cand_peak;
                best_sq = cand_sq;
                best_sq128 = cand_sq128;
                best_r1 = r1;
                best_r2 = r2;
                best_i = i;
                best_k = k;
              }
              continue;
            }
            /* Generic fallback for D > 64. */
            memcpy(tmp_rx, rank_rx, (size_t)ranks * sizeof(int64_t));
            int64_t gu1 = rx->job_unit ? rx->job_unit[j1] : 0;
            if (gu1 > 0) {
              uint64_t m = rx->job_mask[j1];
              while (m) {
                int d = __builtin_ctzll(m);
                m &= m - 1;
                tmp_rx[d * D + hot_lane] -= gu1;
                tmp_rx[d * D + l2] += gu1;
              }
            } else {
              for (int p1 = e1_begin; p1 < e1_end; p1++) {
                int d = rx->dst[p1];
                int64_t v = rx->val[p1];
                tmp_rx[d * D + hot_lane] -= v;
                tmp_rx[d * D + l2] += v;
              }
            }
            int64_t gu2 = rx->job_unit ? rx->job_unit[j2] : 0;
            if (gu2 > 0) {
              uint64_t m = rx->job_mask[j2];
              while (m) {
                int d = __builtin_ctzll(m);
                m &= m - 1;
                tmp_rx[d * D + hot_lane] += gu2;
                tmp_rx[d * D + l2] -= gu2;
              }
            } else {
              for (int q2 = e2_begin; q2 < e2_end; q2++) {
                int d = rx->dst[q2];
                int64_t v = rx->val[q2];
                tmp_rx[d * D + hot_lane] += v;
                tmp_rx[d * D + l2] -= v;
              }
            }
            int64_t cand_peak = 0;
            long double cand_sq = 0;
            for (int r = 0; r < ranks; r++) {
              int64_t tx = rank_tx[r];
              if (r == r1)
                tx -= tx_diff;
              else if (r == r2)
                tx += tx_diff;
              int64_t rxi = tmp_rx[r];
              int64_t m = MAX2(tx, rxi);
              if (m > cand_peak)
                cand_peak = m;
              cand_sq += (long double)tx * (long double)tx +
                         (long double)rxi * (long double)rxi;
            }
            if (cand_peak < best_peak ||
                (cand_peak == best_peak && cand_sq < best_sq - 1e-6L)) {
              best_peak = cand_peak;
              best_sq = cand_sq;
              best_r1 = r1;
              best_r2 = r2;
              best_i = i;
              best_k = k;
            }
          }
        }
      }
    }
    if (best_r1 < 0)
      break;
    int off1 = c->rank_offs[best_r1], off2 = c->rank_offs[best_r2];
    int cap1 = c->rank_caps[best_r1], cap2 = c->rank_caps[best_r2];
    int j1 = parts[off1 + best_i];
    int j2 = parts[off2 + best_k];
    parts[off1 + best_i] = j2;
    parts[off2 + best_k] = j1;
    double dw = c->w[j1] - c->w[j2];
    loads[best_r1] -= dw;
    loads[best_r2] += dw;
    /* Maintain sorted weight arrays for best_r1 and best_r2 (if already built). */
    for (int side = 0; side < 2; side++) {
      int r = side ? best_r2 : best_r1;
      if (!ord_ready[r])
        continue;
      int roff = side ? off2 : off1;
      int rcap = side ? cap2 : cap1;
      int slot = side ? best_k : best_i;
      Pair *ord = ordered + roff;
      int at = 0;
      while (at < rcap && ord[at].id != slot)
        at++;
      Pair key = {c->w[parts[roff + slot]], slot};
      if (at && pair_cmp(&key, ord + at - 1) < 0) {
        do {
          ord[at] = ord[at - 1];
          at--;
        } while (at && pair_cmp(&key, ord + at - 1) < 0);
      } else {
        while (at + 1 < rcap && pair_cmp(&key, ord + at + 1) > 0) {
          ord[at] = ord[at + 1];
          at++;
        }
      }
      ord[at] = key;
    }
    int64_t tx_diff = job_tx[j1] - job_tx[j2];
    rank_tx[best_r1] -= tx_diff;
    rank_tx[best_r2] += tx_diff;
    int l1 = best_r1 % D, l2 = best_r2 % D;
    int64_t *srow1 = send_mat + (size_t)best_r1 * num_nodes;
    int64_t *srow2 = send_mat + (size_t)best_r2 * num_nodes;
    int64_t cu1 = rx->job_unit ? rx->job_unit[j1] : 0;
    int64_t cu2 = rx->job_unit ? rx->job_unit[j2] : 0;
    if (cu1 > 0) {
      uint64_t m = rx->job_mask[j1];
      while (m) {
        int d = __builtin_ctzll(m);
        m &= m - 1;
        rank_rx[d * D + l1] -= cu1;
        rank_rx[d * D + l2] += cu1;
        srow1[d] -= cu1;
        srow2[d] += cu1;
      }
    } else {
      for (int p1 = rx->off[j1]; p1 < rx->off[j1 + 1]; p1++) {
        int d = rx->dst[p1];
        int64_t v = rx->val[p1];
        rank_rx[d * D + l1] -= v;
        rank_rx[d * D + l2] += v;
        srow1[d] -= v;
        srow2[d] += v;
      }
    }
    if (cu2 > 0) {
      uint64_t m = rx->job_mask[j2];
      while (m) {
        int d = __builtin_ctzll(m);
        m &= m - 1;
        rank_rx[d * D + l1] += cu2;
        rank_rx[d * D + l2] -= cu2;
        srow1[d] += cu2;
        srow2[d] -= cu2;
      }
    } else {
      for (int q2 = rx->off[j2]; q2 < rx->off[j2 + 1]; q2++) {
        int d = rx->dst[q2];
        int64_t v = rx->val[q2];
        rank_rx[d * D + l1] += v;
        rank_rx[d * D + l2] -= v;
        srow1[d] += v;
        srow2[d] -= v;
      }
    }
    if (use_fast) {
      int u_best = best_r1 / D;
      int64_t *txl1 = tx_lane + (size_t)l1 * num_nodes;
      int64_t *txl2 = tx_lane + (size_t)l2 * num_nodes;
      int64_t *rxl1 = rx_lane + (size_t)l1 * num_nodes;
      int64_t *rxl2 = rx_lane + (size_t)l2 * num_nodes;
      txl1[u_best] = rank_tx[best_r1];
      txl2[u_best] = rank_tx[best_r2];
      if (cu1 > 0) {
        uint64_t m = rx->job_mask[j1];
        while (m) {
          int d = __builtin_ctzll(m);
          m &= m - 1;
          rxl1[d] -= cu1;
          rxl2[d] += cu1;
        }
      } else {
        for (int p1 = rx->off[j1]; p1 < rx->off[j1 + 1]; p1++) {
          int d = rx->dst[p1];
          int64_t v = rx->val[p1];
          rxl1[d] -= v;
          rxl2[d] += v;
        }
      }
      if (cu2 > 0) {
        uint64_t m = rx->job_mask[j2];
        while (m) {
          int d = __builtin_ctzll(m);
          m &= m - 1;
          rxl1[d] += cu2;
          rxl2[d] -= cu2;
        }
      } else {
        for (int q2 = rx->off[j2]; q2 < rx->off[j2 + 1]; q2++) {
          int d = rx->dst[q2];
          int64_t v = rx->val[q2];
          rxl1[d] += v;
          rxl2[d] -= v;
        }
      }
      rail_update_lane_top_lm(txl1, rxl1, num_nodes, &lane_top1[l1],
                              &lane_top1_node[l1], &lane_top2[l1]);
      rail_update_lane_top_lm(txl2, rxl2, num_nodes, &lane_top1[l2],
                              &lane_top1_node[l2], &lane_top2[l2]);
      cur_sq128 = best_sq128;
    }
    cur_peak = best_peak;
    cur_sq = best_sq;
  }
  release(c, rx_lane);
  release(c, tx_lane);
  release(c, tmp_rx);
  release(c, cand_rx1);
  release(c, cand_j1);
  release(c, cand_i);
  release(c, ord_ready);
  release(c, ordered);
  release(c, loads);
}

static void rail_congestion_repair(Context *c, int *parts,
                                   const uint64_t *node_refs) {
  int ranks = c->ranks, D = c->domain, num_nodes = ranks / D;
  if (D < 2 || num_nodes < 2 || c->np == 0)
    return;
  int64_t *job_tx = alloc(c, (size_t)c->n, sizeof(int64_t));
  int64_t *rank_tx = alloc(c, (size_t)ranks, sizeof(int64_t));
  int64_t *rank_rx = alloc(c, (size_t)ranks, sizeof(int64_t));
  int64_t *send_mat =
      alloc(c, (size_t)ranks * (size_t)num_nodes, sizeof(int64_t));
  RailRxCSR rx = {0};
  if (rail_compute_stats(c, parts, node_refs, job_tx, &rx, rank_tx, rank_rx,
                         send_mat)) {
    rail_descend_perm(c, parts, job_tx, &rx, rank_tx, rank_rx, send_mat);
    rail_refine_swaps(c, parts, job_tx, &rx, rank_tx, rank_rx, send_mat);
    free(rx.off);
    free(rx.dst);
    free(rx.val);
    free(rx.job_mask);
    free(rx.job_unit);
  }
  release(c, send_mat);
  release(c, rank_rx);
  release(c, rank_tx);
  release(c, job_tx);
}
/* Fixed node ownership determines all remote KV destinations. During rank
 * placement, remote sends are counted as soon as their owner is assigned;
 * intra-node deliveries are counted once both owner and consumer are assigned.
 * Final counters are the exact Hybrid traffic, including relay forwarding. */
#if LDBL_MANT_DIG >= 64
typedef int64_t ReceiveTotal;
#else
typedef long double ReceiveTotal;
#endif
typedef struct {
  Context *c;
  int *owner, *owned_ranks, owned_count;
  int *owned_nodes, owned_node_count;
  unsigned char *owned_masks;
  int owned_use_nodes;
  int64_t owned_unit;
  int64_t *owned_totals;
  uint64_t *refs, *rank_needed, *assigned, *cross_nodes;
  const uint64_t *ref_nodes;
  int64_t *ref_offsets;
  unsigned char *ref_lanes;
  int64_t *job_cross, *traffic, *incoming, *incoming_total, *owned;
  int64_t cross_total, cross_length;
  int *cross_index;
  const int64_t *current_cross;
  double *receive_values;
  int64_t cross_peak, intra_peak;
  long double square, total;
  long double *recv_square;
  ReceiveTotal *recv_total;
  uint64_t small_total;
  int64_t *recv_peak;
  int batch, fast_square, cached_square_valid;
  uint64_t square_parts[64], cached_square;
  double batch_square[8], batch_cross[8], batch_intra[8];
} RankPlacement;
static const uint64_t *placement_refs(RankPlacement *g, int p, int words,
                                      uint64_t *expanded) {
  if (!g->ref_nodes)
    return g->refs + (size_t)p * words;
  memset(expanded, 0, (size_t)words * sizeof(uint64_t));
  uint64_t nodes = g->ref_nodes[p];
  int64_t at = g->ref_offsets[p];
  while (nodes) {
    int d = __builtin_ctzll(nodes);
    nodes &= nodes - 1;
    expanded[d / 8] |= (uint64_t)g->ref_lanes[at++] << ((d % 8) * 8);
  }
  return expanded;
}
static void placement_mark(RankPlacement *g, int p, int rank, int words) {
  if (g->ref_nodes) {
    int d = rank / 8;
    uint64_t lower = g->ref_nodes[p] & ((UINT64_C(1) << d) - 1);
    g->ref_lanes[g->ref_offsets[p] + __builtin_popcountll(lower)] |=
        (unsigned char)(1u << (rank % 8));
  } else
    g->refs[(size_t)p * words + rank / 64] |= UINT64_C(1) << (rank % 64);
}
typedef struct {
  int64_t cross_peak, intra_peak;
  long double square;
  int rank;
} RankPlacementKey;
static int placement_key_cmp(const void *va, const void *vb) {
  const RankPlacementKey *a = va, *b = vb;
  if (a->cross_peak != b->cross_peak)
    return a->cross_peak < b->cross_peak ? -1 : 1;
  if (a->intra_peak != b->intra_peak)
    return a->intra_peak < b->intra_peak ? -1 : 1;
  if (a->square != b->square)
    return a->square < b->square ? -1 : 1;
  return (a->rank > b->rank) - (a->rank < b->rank);
}
#if defined(__x86_64__) && defined(__GNUC__)
static __attribute__((target("avx512f,avx512dq"))) void
placement_owned_avx512(RankPlacement *g, int piece, int64_t length,
                       int direct_ref_lanes, int W, const uint64_t *piece_refs,
                       double *lane_square, double *lane_total,
                       double *lane_peak) {
  static const unsigned char counts[16] = {0, 1, 1, 2, 1, 2, 2, 3,
                                           1, 2, 2, 3, 2, 3, 3, 4};
  __m512d vsquares = _mm512_setzero_pd();
  __m512d vtotals = _mm512_setzero_pd();
  __m512d vpeaks = _mm512_setzero_pd();
  __m512i vlen_i = _mm512_set1_epi64(length);
  __m512d vlen_d = _mm512_set1_pd((double)length);
  __m512i vzero = _mm512_setzero_si512();
  if (g->owned_use_nodes) {
    for (int i = 0; i < g->owned_node_count; i++) {
      int nd = g->owned_nodes[i];
      _mm512_storeu_si512((void *)(g->owned + nd * 8), vzero);
      g->owned_totals[nd] = 0;
    }
  } else {
    for (int i = 0; i < g->owned_count; i++)
      g->owned[g->owned_ranks[i]] = 0;
    for (int i = 0; i < g->owned_node_count; i++)
      g->owned_totals[g->owned_nodes[i]] = 0;
  }
  g->owned_count = g->owned_node_count = 0;
  g->owned_use_nodes = 1;
  g->owned_unit = length;
  if (direct_ref_lanes) {
    uint64_t rnodes = g->ref_nodes[piece];
    int64_t at = g->ref_offsets[piece];
    const unsigned char *rlanes = g->ref_lanes;
    const double *rvals = g->receive_values;
    int64_t *owned = g->owned;
    int *onodes = g->owned_nodes;
    unsigned char *omasks = g->owned_masks;
    int64_t *ototals = g->owned_totals;
    int cnt = 0;
    while (rnodes) {
      int nd = __builtin_ctzll(rnodes);
      rnodes &= rnodes - 1;
      unsigned mask = rlanes[at++];
      if (!mask)
        continue;
      onodes[cnt] = nd;
      omasks[cnt] = (unsigned char)mask;
      cnt++;
      ototals[nd] = (int64_t)(counts[mask & 15] + counts[mask >> 4]) * length;
      __mmask8 km = (__mmask8)mask;
      int rank = nd * 8;
      _mm512_storeu_si512((void *)(owned + rank),
                          _mm512_maskz_mov_epi64(km, vlen_i));
      __m512d before = _mm512_loadu_pd(rvals + rank);
      __m512d after = _mm512_add_pd(before, vlen_d);
      __m512d term = _mm512_mul_pd(
          vlen_d, _mm512_add_pd(_mm512_add_pd(before, before), vlen_d));
      vsquares = _mm512_mask_add_pd(vsquares, km, vsquares, term);
      vtotals = _mm512_mask_add_pd(vtotals, km, vtotals, vlen_d);
      vpeaks = _mm512_mask_max_pd(vpeaks, km, vpeaks, after);
    }
    g->owned_node_count = cnt;
  } else {
    int cnt = 0;
    for (int word = 0; word < W; word++) {
      uint64_t remaining = piece_refs[word];
      while (remaining) {
        int shift = __builtin_ctzll(remaining) & ~7,
            nd = word * 8 + shift / 8;
        unsigned mask = (unsigned)(remaining >> shift) & 255;
        remaining &= ~(UINT64_C(255) << shift);
        g->owned_nodes[cnt] = nd;
        g->owned_masks[cnt] = (unsigned char)mask;
        cnt++;
        g->owned_totals[nd] =
            (int64_t)(counts[mask & 15] + counts[mask >> 4]) * length;
        __mmask8 km = (__mmask8)mask;
        int rank = nd * 8;
        _mm512_storeu_si512((void *)(g->owned + rank),
                            _mm512_maskz_mov_epi64(km, vlen_i));
        __m512d before = _mm512_loadu_pd(g->receive_values + rank);
        __m512d after = _mm512_add_pd(before, vlen_d);
        __m512d term = _mm512_mul_pd(
            vlen_d, _mm512_add_pd(_mm512_add_pd(before, before), vlen_d));
        vsquares = _mm512_mask_add_pd(vsquares, km, vsquares, term);
        vtotals = _mm512_mask_add_pd(vtotals, km, vtotals, vlen_d);
        vpeaks = _mm512_mask_max_pd(vpeaks, km, vpeaks, after);
      }
    }
    g->owned_node_count = cnt;
  }
  _mm512_storeu_pd(lane_square, vsquares);
  _mm512_storeu_pd(lane_total, vtotals);
  _mm512_storeu_pd(lane_peak, vpeaks);
}

static __attribute__((target("avx512f,avx512dq"))) void
placement_batch_avx512(RankPlacement *g, int job, int R, int D) {
  __m512d vsq = _mm512_setzero_pd();
  __m512d vcp = _mm512_setzero_pd();
  __m512d vip = _mm512_setzero_pd();
  const int64_t *tcross = g->traffic + R;
  const int64_t *tintra = g->traffic + 2 * R;
  uint64_t nodes = g->cross_nodes ? g->cross_nodes[job] : 0;
  int next = 0;
  if (g->cross_length >= 0) {
    if (g->cross_length > 0) {
      __m512d added = _mm512_set1_pd((double)g->cross_length);
      while (nodes) {
        int d = __builtin_ctzll(nodes);
        nodes &= nodes - 1;
        __m512i raw = _mm512_loadu_si512((const void *)(tcross + d * 8));
        __m512d before = _mm512_cvtepi64_pd(raw);
        __m512d after = _mm512_add_pd(before, added);
        vsq = _mm512_add_pd(
            vsq, _mm512_mul_pd(added, _mm512_add_pd(_mm512_add_pd(before, before), added)));
        vcp = _mm512_max_pd(vcp, after);
      }
    }
  } else {
    while (g->cross_nodes ? nodes : next < D) {
      int d;
      if (g->cross_nodes) {
        d = __builtin_ctzll(nodes);
        nodes &= nodes - 1;
      } else
        d = next++;
      int64_t len = g->current_cross[d];
      if (!len)
        continue;
      __m512d added = _mm512_set1_pd((double)len);
      __m512i raw = _mm512_loadu_si512((const void *)(tcross + d * 8));
      __m512d before = _mm512_cvtepi64_pd(raw);
      __m512d after = _mm512_add_pd(before, added);
      vsq = _mm512_add_pd(
          vsq, _mm512_mul_pd(added, _mm512_add_pd(_mm512_add_pd(before, before), added)));
      vcp = _mm512_max_pd(vcp, after);
    }
  }
  const int *onodes = g->owned_nodes;
  const int64_t *ototals = g->owned_totals;
  const int64_t *owned = g->owned;
  for (int i = 0; i < g->owned_node_count; i++) {
    int d = onodes[i];
    __m512d total = _mm512_set1_pd((double)ototals[d]);
    __m512i raw = _mm512_loadu_si512((const void *)(tintra + d * 8));
    __m512i ow = _mm512_loadu_si512((const void *)(owned + d * 8));
    __m512d before = _mm512_cvtepi64_pd(raw);
    __m512d added = _mm512_sub_pd(total, _mm512_cvtepi64_pd(ow));
    __m512d after = _mm512_add_pd(before, added);
    vsq = _mm512_add_pd(
        vsq, _mm512_mul_pd(added, _mm512_add_pd(_mm512_add_pd(before, before), added)));
    vip = _mm512_max_pd(vip, after);
  }
  _mm512_storeu_pd(g->batch_square, vsq);
  _mm512_storeu_pd(g->batch_cross, vcp);
  _mm512_storeu_pd(g->batch_intra, vip);
}
#endif

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("default", "avx2", "arch=x86-64-v4")))
#endif
static void placement_prepare(RankPlacement *g, int job, int node,
                              const double *scores, double best) {
  Context *c = g->c;
  int R = c->ranks, L = c->domain, D = R / L, W = (R + 63) / 64;
  int power2 = (L & (L - 1)) == 0, shift_lane = __builtin_ctz((unsigned)L);
  int piece =
      c->ooff[job + 1] - c->ooff[job] == 1 ? c->opieces[c->ooff[job]] : -1;
  int64_t length = piece >= 0 ? c->plen[piece] : 0;
  uint64_t expanded[8];
  int direct_ref_lanes = (piece >= 0 && L == 8 && g->ref_nodes != NULL);
  const uint64_t *piece_refs =
      (piece >= 0 && !direct_ref_lanes) ? placement_refs(g, piece, W, expanded)
                                        : NULL;
  /* A single owned piece has equal traffic to every remote destination. */
  g->cross_length = piece >= 0 && g->cross_nodes ? length : -1;
  g->current_cross = g->cross_index
                         ? (g->cross_index[job] >= 0
                                ? g->job_cross + (size_t)g->cross_index[job] * D
                                : NULL)
                         : g->job_cross + (size_t)job * D;
  int64_t cross_total = 0;
  if (g->cross_length >= 0)
    cross_total = (int64_t)__builtin_popcountll(g->cross_nodes[job]) * length;
  else {
    if (g->cross_nodes) {
      uint64_t mask = g->cross_nodes[job];
      while (mask) {
        int d = __builtin_ctzll(mask);
        mask &= mask - 1;
        cross_total += g->current_cross[d];
      }
    } else
      for (int d = 0; d < D; d++)
        cross_total += g->current_cross[d];
  }
  g->cross_total = cross_total;
  long double possible = (long double)length * R;
  int vector_owner = L == 8 && length > 0 && g->total + possible < 0x1p53L &&
                     possible * (2 * g->total + possible) < 0x1p53L;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
  vector_owner = vector_owner && __builtin_cpu_supports("avx2");
#else
  vector_owner = 0;
#endif
  if (vector_owner && !direct_ref_lanes) {
    int used = 0;
    for (int w = 0; w < W; w++)
      used += __builtin_popcountll(piece_refs[w]);
    vector_owner = used >= 8;
  }
  long double square_sum = 0;
  ReceiveTotal receive_sum = 0;
  g->small_total =
      g->total >= 0 && g->total < 0x1p32L ? (uint64_t)g->total : UINT64_MAX;
  uint64_t exact_square_sum = 0;
  g->fast_square = 0;
  g->cached_square_valid = g->square >= 0 && g->square < 0x1p64L;
  if (g->cached_square_valid)
    g->cached_square = (uint64_t)g->square;
  if (vector_owner) {
    /* The bound above keeps all products and lane sums exact in binary64. */
    double lane_square[8], lane_total[8], lane_peak[8];
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq")) {
      placement_owned_avx512(g, piece, length, direct_ref_lanes, W, piece_refs,
                             lane_square, lane_total, lane_peak);
    } else
#endif
    {
      static const unsigned char counts[16] = {0, 1, 1, 2, 1, 2, 2, 3,
                                               1, 2, 2, 3, 2, 3, 3, 4};
      if (g->owned_use_nodes) {
        for (int i = 0; i < g->owned_node_count; i++) {
          int nd = g->owned_nodes[i];
          memset(g->owned + nd * 8, 0, 8 * sizeof(int64_t));
          g->owned_totals[nd] = 0;
        }
      } else {
        for (int i = 0; i < g->owned_count; i++)
          g->owned[g->owned_ranks[i]] = 0;
        for (int i = 0; i < g->owned_node_count; i++)
          g->owned_totals[g->owned_nodes[i]] = 0;
      }
      g->owned_count = g->owned_node_count = 0;
      g->owned_use_nodes = 1;
      g->owned_unit = length;
      typedef double Double4 __attribute__((vector_size(32)));
      typedef uint64_t Bits4 __attribute__((vector_size(32)));
      Double4 squares[2] = {{0}}, totals[2] = {{0}}, peaks[2] = {{0}};
      Bits4 lengths = {(uint64_t)length, (uint64_t)length, (uint64_t)length,
                       (uint64_t)length};
      if (direct_ref_lanes) {
        static const uint64_t sel_lut[16][4] = {
            {0, 0, 0, 0},
            {~UINT64_C(0), 0, 0, 0},
            {0, ~UINT64_C(0), 0, 0},
            {~UINT64_C(0), ~UINT64_C(0), 0, 0},
            {0, 0, ~UINT64_C(0), 0},
            {~UINT64_C(0), 0, ~UINT64_C(0), 0},
            {0, ~UINT64_C(0), ~UINT64_C(0), 0},
            {~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), 0},
            {0, 0, 0, ~UINT64_C(0)},
            {~UINT64_C(0), 0, 0, ~UINT64_C(0)},
            {0, ~UINT64_C(0), 0, ~UINT64_C(0)},
            {~UINT64_C(0), ~UINT64_C(0), 0, ~UINT64_C(0)},
            {0, 0, ~UINT64_C(0), ~UINT64_C(0)},
            {~UINT64_C(0), 0, ~UINT64_C(0), ~UINT64_C(0)},
            {0, ~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0)},
            {~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0)},
        };
        Bits4 dlen_bits = (Bits4)(Double4){(double)length, (double)length,
                                           (double)length, (double)length};
        uint64_t rnodes = g->ref_nodes[piece];
        int64_t at = g->ref_offsets[piece];
        while (rnodes) {
          int nd = __builtin_ctzll(rnodes);
          rnodes &= rnodes - 1;
          unsigned mask = g->ref_lanes[at++];
          if (!mask)
            continue;
          int idx = g->owned_node_count++;
          g->owned_nodes[idx] = nd;
          g->owned_masks[idx] = (unsigned char)mask;
          g->owned_totals[nd] =
              (int64_t)(counts[mask & 15] + counts[mask >> 4]) * length;
          unsigned lo4 = mask & 15;
          if (lo4) {
            Bits4 select;
            memcpy(&select, sel_lut[lo4], sizeof(select));
            Bits4 owned = select & lengths;
            int rank = nd * 8;
            memcpy(g->owned + rank, &owned, sizeof(owned));
            Double4 increment = (Double4)(select & dlen_bits), before;
            memcpy(&before, g->receive_values + rank, sizeof(before));
            squares[0] += increment * (before * 2 + increment);
            totals[0] += increment;
            Double4 after = (Double4)((Bits4)(before + increment) & select);
            Bits4 larger = (Bits4)(after > peaks[0]);
            peaks[0] = (Double4)((larger & (Bits4)after) |
                                 (~larger & (Bits4)peaks[0]));
          }
          unsigned hi4 = mask >> 4;
          if (hi4) {
            Bits4 select;
            memcpy(&select, sel_lut[hi4], sizeof(select));
            Bits4 owned = select & lengths;
            int rank = nd * 8 + 4;
            memcpy(g->owned + rank, &owned, sizeof(owned));
            Double4 increment = (Double4)(select & dlen_bits), before;
            memcpy(&before, g->receive_values + rank, sizeof(before));
            squares[1] += increment * (before * 2 + increment);
            totals[1] += increment;
            Double4 after = (Double4)((Bits4)(before + increment) & select);
            Bits4 larger = (Bits4)(after > peaks[1]);
            peaks[1] = (Double4)((larger & (Bits4)after) |
                                 (~larger & (Bits4)peaks[1]));
          }
        }
      } else
      for (int word = 0; word < W; word++) {
        uint64_t remaining = piece_refs[word];
        while (remaining) {
          int shift = __builtin_ctzll(remaining) & ~7,
              nd = word * 8 + shift / 8;
          unsigned mask = (unsigned)(remaining >> shift) & 255;
          remaining &= ~(UINT64_C(255) << shift);
          if (mask) {
            int idx = g->owned_node_count++;
            g->owned_nodes[idx] = nd;
            g->owned_masks[idx] = (unsigned char)mask;
            g->owned_totals[nd] =
                (int64_t)(counts[mask & 15] + counts[mask >> 4]) * length;
          }
          for (int half = 0; half < 2; half++) {
            unsigned bits = mask >> (half * 4);
            Bits4 select = {
                UINT64_C(0) - (bits & 1), UINT64_C(0) - ((bits >> 1) & 1),
                UINT64_C(0) - ((bits >> 2) & 1), UINT64_C(0) - ((bits >> 3) & 1)};
            Bits4 owned = select & lengths;
            int rank = nd * 8 + half * 4;
            memcpy(g->owned + rank, &owned, sizeof(owned));
            Double4 increment = (Double4)(select &
                                          (Bits4)(Double4){
                                              (double)length, (double)length,
                                              (double)length, (double)length}),
                    before;
            memcpy(&before, g->receive_values + rank, sizeof(before));
            squares[half] += increment * (before * 2 + increment);
            totals[half] += increment;
            Double4 after = (Double4)((Bits4)(before + increment) & select);
            Bits4 larger = (Bits4)(after > peaks[half]);
            peaks[half] = (Double4)((larger & (Bits4)after) |
                                    (~larger & (Bits4)peaks[half]));
          }
        }
      }
      memcpy(lane_square, squares, sizeof(lane_square));
      memcpy(lane_total, totals, sizeof(lane_total));
      memcpy(lane_peak, peaks, sizeof(lane_peak));
    }
    g->fast_square = 1;
    for (int lane = 0; lane < 8; lane++) {
      g->square_parts[lane] = (uint64_t)lane_square[lane];
      exact_square_sum += g->square_parts[lane];
      g->recv_total[lane] = lane_total[lane];
      receive_sum += lane_total[lane];
      g->recv_peak[lane] = (int64_t)lane_peak[lane];
    }
  } else {
    if (g->owned_use_nodes) {
      for (int i = 0; i < g->owned_node_count; i++) {
        int nd = g->owned_nodes[i];
        memset(g->owned + nd * 8, 0, 8 * sizeof(int64_t));
        g->owned_totals[nd] = 0;
      }
      g->owned_use_nodes = 0;
    } else {
      for (int i = 0; i < g->owned_count; i++)
        g->owned[g->owned_ranks[i]] = 0;
      for (int i = 0; i < g->owned_node_count; i++)
        g->owned_totals[g->owned_nodes[i]] = 0;
    }
    g->owned_count = 0;
    g->owned_node_count = 0;
    for (int64_t i = c->ooff[job]; i < c->ooff[job + 1]; i++) {
      int p = c->opieces[i];
      if (L == 8 && g->ref_nodes) {
        uint64_t rnodes = g->ref_nodes[p];
        int64_t at = g->ref_offsets[p];
        int64_t plen = c->plen[p];
        while (rnodes) {
          int nd = __builtin_ctzll(rnodes);
          rnodes &= rnodes - 1;
          unsigned mask = g->ref_lanes[at++];
          while (mask) {
            int r = nd * 8 + __builtin_ctz(mask);
            mask &= mask - 1;
            if (!g->owned[r] && plen)
              g->owned_ranks[g->owned_count++] = r;
            g->owned[r] += plen;
          }
        }
        continue;
      }
      const uint64_t *refs =
          piece == p ? piece_refs : placement_refs(g, p, W, expanded);
      for (int w = 0; w < W; w++) {
        uint64_t mask = refs[w];
        while (mask) {
          int r = w * 64 + __builtin_ctzll(mask);
          mask &= mask - 1;
          if (!g->owned[r] && c->plen[p])
            g->owned_ranks[g->owned_count++] = r;
          g->owned[r] += c->plen[p];
        }
      }
    }
    /* Ownership adds the same receive increment for every candidate except
     * its own lane. Summarize this shared vector once, not once per candidate.
     */
    memset(g->recv_peak, 0, L * sizeof(int64_t));
    long double owner_tokens = piece >= 0 ? length : 0;
    if (piece < 0)
      for (int64_t i = c->ooff[job]; i < c->ooff[job + 1]; i++)
        owner_tokens += c->plen[c->opieces[i]];
    int integer_receive =
        L <= 64 && g->total + owner_tokens * R < 4294967296.0L;
    if (integer_receive) {
      uint64_t squares[64], totals[64], sum = 0, total = 0;
      memset(squares, 0, (size_t)L * sizeof(uint64_t));
      memset(totals, 0, (size_t)L * sizeof(uint64_t));
      for (int i = 0; i < g->owned_count; i++) {
        int r = g->owned_ranks[i], l = power2 ? (r & (L - 1)) : r % L,
            d = power2 ? (r >> shift_lane) : r / L;
        uint64_t value = g->owned[r];
        uint64_t change = value * ((uint64_t)g->traffic[3 * R + r] * 2 + value);
        squares[l] += change;
        sum += change;
        totals[l] += value;
        total += value;
        g->recv_peak[l] =
            MAX2(g->recv_peak[l], g->traffic[3 * R + r] + (int64_t)value);
        if (!g->owned_totals[d])
          g->owned_nodes[g->owned_node_count++] = d;
        g->owned_totals[d] += value;
      }
      for (int l = 0; l < L; l++) {
        g->square_parts[l] = squares[l];
        g->recv_total[l] = totals[l];
      }
      exact_square_sum = sum;
      g->fast_square = 1;
      receive_sum = total;
    } else {
      memset(g->recv_square, 0, L * sizeof(long double));
      memset(g->recv_total, 0, L * sizeof(ReceiveTotal));
      for (int i = 0; i < g->owned_count; i++) {
        int r = g->owned_ranks[i], l = power2 ? (r & (L - 1)) : r % L,
            d = power2 ? (r >> shift_lane) : r / L;
        int64_t value = g->owned[r];
        long double change = (long double)value *
                             ((long double)g->traffic[3 * R + r] * 2 + value);
        g->recv_square[l] += change;
        square_sum += change;
        g->recv_total[l] += value;
        receive_sum += value;
        g->recv_peak[l] = MAX2(g->recv_peak[l], g->traffic[3 * R + r] + value);
        if (!g->owned_totals[d])
          g->owned_nodes[g->owned_node_count++] = d;
        g->owned_totals[d] += value;
      }
    }
  }
  int64_t peak = 0, second = 0;
  int peak_lane = -1;
  for (int l = 0; l < L; l++) {
    int64_t value = g->recv_peak[l];
    if (value > peak) {
      second = peak;
      peak = value;
      peak_lane = l;
    } else
      second = MAX2(second, value);
  }
  for (int l = 0; l < L; l++) {
    if (g->fast_square)
      g->square_parts[l] = exact_square_sum - g->square_parts[l];
    else
      g->recv_square[l] = square_sum - g->recv_square[l];
    g->recv_total[l] = receive_sum - g->recv_total[l];
    g->recv_peak[l] = l == peak_lane ? second : peak;
  }
  /* Many pieces have the same sender lane and destination candidate. Sum
   * those contributions in the small lane matrix before touching endpoints. */
  memset(g->incoming, 0, (size_t)L * L * sizeof(int64_t));
  if (c->need_bits) {
    int words = (c->np + 63) / 64, shift = c->need_shift[job] / 64;
    if (L <= 16) {
      int cands[16], nc = 0;
      const uint64_t *seen_ptrs[16];
      for (int l = 0; l < L; l++) {
        if (scores[l] == best) {
          cands[nc] = l;
          seen_ptrs[nc] = g->rank_needed + (size_t)(node * L + l) * words;
          nc++;
        }
      }
      if (nc > 0) {
        for (int64_t w = c->noff[job]; w < c->noff[job + 1]; w++) {
          int word = shift + (int)(w - c->noff[job]);
          uint64_t assigned = c->need_bits[w] & g->assigned[word];
          if (!assigned)
            continue;
          uint64_t seen_w[16];
          uint64_t all_seen = seen_w[0] = seen_ptrs[0][word];
          for (int ci = 1; ci < nc; ci++) {
            uint64_t sw = seen_ptrs[ci][word];
            seen_w[ci] = sw;
            all_seen &= sw;
          }
          uint64_t todo = assigned & ~all_seen;
          while (todo) {
            int bit_idx = __builtin_ctzll(todo);
            uint64_t bit = UINT64_C(1) << bit_idx;
            todo &= todo - 1;
            int p = word * 64 + bit_idx;
            int owner = g->owner[c->powner[p]];
            int lane = power2 ? (owner & (L - 1)) : owner % L;
            int64_t plen = c->plen[p];
            for (int ci = 0; ci < nc; ci++) {
              int l = cands[ci];
              if (l != lane && !(seen_w[ci] & bit))
                g->incoming[(size_t)l * L + lane] += plen;
            }
          }
        }
      }
    } else
      for (int64_t w = c->noff[job]; w < c->noff[job + 1]; w++) {
        int word = shift + (int)(w - c->noff[job]);
        uint64_t assigned = c->need_bits[w] & g->assigned[word];
        if (!assigned)
          continue;
        for (int l = 0; l < L; l++) {
          if (scores[l] != best)
            continue;
          const uint64_t *seen = g->rank_needed + (size_t)(node * L + l) * words;
          uint64_t bits = assigned & ~seen[word];
          while (bits) {
            int p = word * 64 + __builtin_ctzll(bits),
                owner = g->owner[c->powner[p]];
            int lane = power2 ? (owner & (L - 1)) : owner % L;
            if (lane != l)
              g->incoming[(size_t)l * L + lane] += c->plen[p];
            bits &= bits - 1;
          }
        }
      }
  } else {
    int need_count;
    const int *needs = needed_pieces(c, job, &need_count);
    for (int i = 0; i < need_count; i++) {
      int p = needs[i], src = g->owner[c->powner[p]];
      if (src < 0)
        continue;
      int lane = power2 ? (src & (L - 1)) : src % L;
      const uint64_t *refs = placement_refs(g, p, W, expanded);
      for (int l = 0; l < L; l++) {
        int dst = node * L + l;
        if (scores[l] == best && lane != l &&
            !(refs[dst / 64] & (UINT64_C(1) << (dst % 64))))
          g->incoming[(size_t)l * L + lane] += c->plen[p];
      }
    }
  }
  for (int l = 0; l < L; l++) {
    int64_t total = 0;
    for (int src = 0; src < L; src++)
      total += g->incoming[(size_t)l * L + src];
    g->incoming_total[l] = total;
  }
  /* Batch candidate lanes only while every product and partial sum is an
   * exactly representable integer. Larger traffic retains scalar arithmetic. */
  g->batch = 0;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
  int64_t incoming_max = 0;
  int candidates = 0;
  for (int l = 0; l < L; l++) {
    incoming_max = MAX2(incoming_max, g->incoming_total[l]);
    candidates += scores[l] == best;
  }
  long double delta =
      2 * ((long double)cross_total + receive_sum + incoming_max);
  if (L == 8 && candidates >= 3 && LDBL_MANT_DIG >= 64 &&
      __builtin_cpu_supports("avx2") && g->total + delta < 4294967296.0L &&
      delta * (2 * g->total + delta) < 0x1p53L) {
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq")) {
      placement_batch_avx512(g, job, R, D);
    } else {
      typedef double BatchD4 __attribute__((vector_size(32)));
      typedef int64_t BatchI4 __attribute__((vector_size(32)));
      BatchD4 square[2] = {{0}}, cross_peak[2] = {{0}}, intra_peak[2] = {{0}};
      uint64_t nodes = g->cross_nodes ? g->cross_nodes[job] : 0;
      int next = 0;
      while (g->cross_nodes ? nodes : next < D) {
        int d;
        if (g->cross_nodes) {
          d = __builtin_ctzll(nodes);
          nodes &= nodes - 1;
        } else
          d = next++;
        int64_t len =
            g->cross_length >= 0 ? g->cross_length : g->current_cross[d];
        if (!len)
          continue;
        BatchD4 added = {(double)len, (double)len, (double)len, (double)len};
        for (int half = 0; half < 2; half++) {
          BatchI4 raw;
          memcpy(&raw, g->traffic + R + d * 8 + half * 4, sizeof(raw));
          BatchD4 before = __builtin_convertvector(raw, BatchD4),
                  after = before + added;
          square[half] += added * (before * 2 + added);
          BatchI4 mask = (BatchI4)(after > cross_peak[half]);
          cross_peak[half] = (BatchD4)((mask & (BatchI4)after) |
                                       (~mask & (BatchI4)cross_peak[half]));
        }
      }
      for (int i = 0; i < g->owned_node_count; i++) {
        int d = g->owned_nodes[i];
        BatchD4 total = {(double)g->owned_totals[d], (double)g->owned_totals[d],
                         (double)g->owned_totals[d], (double)g->owned_totals[d]};
        for (int half = 0; half < 2; half++) {
          BatchI4 raw, owned;
          memcpy(&raw, g->traffic + 2 * R + d * 8 + half * 4, sizeof(raw));
          memcpy(&owned, g->owned + d * 8 + half * 4, sizeof(owned));
          BatchD4 before = __builtin_convertvector(raw, BatchD4),
                  added = total - __builtin_convertvector(owned, BatchD4),
                  after = before + added;
          square[half] += added * (before * 2 + added);
          BatchI4 mask = (BatchI4)(after > intra_peak[half]);
          intra_peak[half] = (BatchD4)((mask & (BatchI4)after) |
                                       (~mask & (BatchI4)intra_peak[half]));
        }
      }
      memcpy(g->batch_square, square, sizeof(square));
      memcpy(g->batch_cross, cross_peak, sizeof(cross_peak));
      memcpy(g->batch_intra, intra_peak, sizeof(intra_peak));
    }
    g->batch = 1;
  }
#endif
}
static RankPlacementKey placement_probe(RankPlacement *g, int job, int node,
                                        int l, int D) {
  int R = g->c->ranks, L = g->c->domain, dst = node * L + l;
  RankPlacementKey k = {g->cross_peak, MAX2(g->intra_peak, g->recv_peak[l]), 0,
                        l};
#if LDBL_MANT_DIG >= 64
  uint64_t extra =
      (uint64_t)g->cross_total + g->recv_total[l] + g->incoming_total[l];
  int exact = g->small_total <= UINT32_MAX &&
              extra <= (UINT32_MAX - g->small_total) / 2;
#else
  int exact = 0;
#endif
  uint64_t square = 0;
  if (exact) {
    if (g->fast_square && g->cached_square_valid &&
        g->square_parts[l] <= UINT64_MAX - g->cached_square)
      square = g->cached_square + g->square_parts[l];
    else
      square = (uint64_t)(g->square + (g->fast_square
                                           ? (long double)g->square_parts[l]
                                           : g->recv_square[l]));
  }
#define ADD_ENDPOINT(endpoint, amount, field)                                  \
  do {                                                                         \
    int ep = (endpoint);                                                       \
    int64_t delta = (amount);                                                  \
    if (delta) {                                                               \
      int64_t old = g->traffic[ep], value = old + delta;                       \
      k.field = MAX2(k.field, value);                                          \
      square += (uint64_t)delta * ((uint64_t)old * 2 + (uint64_t)delta);       \
    }                                                                          \
  } while (0)
  if (g->batch) {
    k.cross_peak = MAX2(k.cross_peak, (int64_t)g->batch_cross[l]);
    k.intra_peak = MAX2(k.intra_peak, (int64_t)g->batch_intra[l]);
    square += (uint64_t)g->batch_square[l];
  } else if (g->cross_nodes) {
    uint64_t mask = g->cross_nodes[job];
    while (mask) {
      int d = __builtin_ctzll(mask);
      mask &= mask - 1;
      ADD_ENDPOINT(R + d * L + l,
                   g->cross_length >= 0 ? g->cross_length : g->current_cross[d],
                   cross_peak);
    }
  } else
    for (int d = 0; d < D; d++)
      ADD_ENDPOINT(R + d * L + l, g->current_cross[d], cross_peak);
  ADD_ENDPOINT(dst, g->cross_total, cross_peak);
  for (int i = 0; !g->batch && i < g->owned_node_count; i++) {
    int d = g->owned_nodes[i];
    ADD_ENDPOINT(2 * R + d * L + l, g->owned_totals[d] - g->owned[d * L + l],
                 intra_peak);
  }
  for (int lane = 0; lane < L; lane++)
    ADD_ENDPOINT(2 * R + node * L + lane, g->incoming[(size_t)l * L + lane],
                 intra_peak);
  ADD_ENDPOINT(3 * R + dst, g->incoming_total[l], intra_peak);
#undef ADD_ENDPOINT
  if (exact)
    k.square = (long double)square;
  else {
    k.square = 0;
    for (int i = 0; i < 4 * R; i++) {
      int64_t delta = 0, received = 0;
      if (i < R)
        delta = i == dst ? g->cross_total : 0;
      else if (i < 2 * R) {
        int rank = i - R;
        if (rank % L == l)
          delta = g->cross_length >= 0
                      ? (int64_t)((g->cross_nodes[job] >> (rank / L)) & 1) *
                            g->cross_length
                      : (g->current_cross ? g->current_cross[rank / L] : 0);
      } else if (i < 3 * R) {
        int rank = i - 2 * R;
        if (rank % L == l)
          delta = g->owned_totals[rank / L] - g->owned[rank];
        if (rank / L == node)
          delta += g->incoming[(size_t)l * L + rank % L];
      } else {
        int rank = i - 3 * R;
        if (rank == dst)
          delta = g->incoming_total[l];
        if (rank % L != l)
          received = g->owned[rank];
      }
      long double value = g->traffic[i] + delta + received;
      k.square += value * value;
    }
  }
  return k;
}
#if defined(__x86_64__) && defined(__GNUC__)
static __attribute__((target("avx512f"))) void
commit_owned_nodes_avx512(RankPlacement *g, int R, int winner) {
  int64_t u = g->owned_unit;
  __m512i vu = _mm512_set1_epi64(u);
  __m512d vud = _mm512_set1_pd((double)u);
  unsigned keep = ~(1u << winner);
  int64_t *tbase = g->traffic + 3 * R;
  double *rbase = g->receive_values;
  for (int i = 0; i < g->owned_node_count; i++) {
    unsigned m = g->owned_masks[i] & keep;
    if (!m)
      continue;
    int off = g->owned_nodes[i] * 8;
    __mmask8 km = (__mmask8)m;
    __m512i tv = _mm512_loadu_si512((const void *)(tbase + off));
    _mm512_storeu_si512((void *)(tbase + off), _mm512_mask_add_epi64(tv, km, tv, vu));
    __m512d rv = _mm512_loadu_pd(rbase + off);
    _mm512_storeu_pd(rbase + off, _mm512_mask_add_pd(rv, km, rv, vud));
  }
}
#endif

static void assign_hybrid_ranks(Context *c, const int *node_owner,
                                const uint64_t *node_refs, int *parts,
                                double *timings) {
  int R = c->ranks, L = c->domain, D = R / L, n = c->n;
  double start = seconds();
  RankPlacement state = {.c = c}, *g = &state;
  g->owner = alloc(c, n, sizeof(int));
  for (int j = 0; j < n; j++)
    g->owner[j] = -1;
  if (L == 8 && node_refs) {
    g->ref_nodes = node_refs;
    g->ref_offsets = alloc(c, (size_t)c->np + 1, sizeof(int64_t));
    for (int p = 0; p < c->np; p++)
      g->ref_offsets[p + 1] =
          g->ref_offsets[p] + __builtin_popcountll(node_refs[p]);
    g->ref_lanes = alloc(c, g->ref_offsets[c->np], 1);
  } else
    g->refs = alloc(c, (size_t)c->np * ((R + 63) / 64), sizeof(uint64_t));
  if (c->need_bits) {
    g->rank_needed =
        alloc(c, (size_t)R * ((c->np + 63) / 64), sizeof(uint64_t));
    g->assigned = alloc(c, (c->np + 63) / 64, sizeof(uint64_t));
  }
  g->owned = alloc(c, R, sizeof(int64_t));
  g->receive_values = alloc(c, R, sizeof(double));
  g->owned_ranks = alloc(c, R, sizeof(int));
  g->owned_nodes = alloc(c, D, sizeof(int));
  g->owned_masks = alloc(c, D, sizeof(unsigned char));
  g->owned_totals = alloc(c, D, sizeof(int64_t));
  g->recv_square = alloc(c, L, sizeof(long double));
  g->recv_total = alloc(c, L, sizeof(ReceiveTotal));
  g->recv_peak = alloc(c, L, sizeof(int64_t));
  g->incoming = alloc(c, (size_t)L * L, sizeof(int64_t));
  g->incoming_total = alloc(c, L, sizeof(int64_t));
  g->traffic = alloc(c, (size_t)4 * R, sizeof(int64_t));
  if (node_refs) {
    /* Single-piece jobs use a length plus a node bitmap. Only multi-piece jobs
     * with remote consumers need a row of per-node token counts. */
    g->cross_nodes = alloc(c, n, sizeof(uint64_t));
    g->cross_index = alloc(c, n, sizeof(int));
    for (int p = 0; p < c->np; p++) {
      int job = c->powner[p];
      g->cross_nodes[job] |= node_refs[p] & ~(UINT64_C(1) << node_owner[job]);
    }
    int rows = 0;
    for (int j = 0; j < n; j++)
      g->cross_index[j] =
          g->cross_nodes[j] && c->ooff[j + 1] - c->ooff[j] != 1 ? rows++ : -1;
    g->job_cross = alloc(c, (size_t)rows * D, sizeof(int64_t));
    for (int p = 0; p < c->np; p++) {
      int job = c->powner[p], row = g->cross_index[job];
      if (row < 0)
        continue;
      uint64_t mask = node_refs[p] & ~(UINT64_C(1) << node_owner[job]);
      while (mask) {
        int d = __builtin_ctzll(mask);
        mask &= mask - 1;
        g->job_cross[(size_t)row * D + d] += c->plen[p];
      }
    }
  } else {
    g->job_cross = alloc(c, (size_t)n * D, sizeof(int64_t));
    int *seen = alloc(c, D, sizeof(int));
    for (int p = 0; p < c->np; p++) {
      int job = c->powner[p], source = node_owner[job];
      for (int64_t i = c->coff[p]; i < c->coff[p + 1]; i++) {
        int d = node_owner[consumer_at(c, p, i)];
        if (d != source && seen[d] != p + 1) {
          seen[d] = p + 1;
          g->job_cross[(size_t)job * D + d] += c->plen[p];
        }
      }
    }
    release(c, seen);
  }
  Stage **stages = alloc(c, D, sizeof(Stage *));
  int *node_jobs = alloc(c, n, sizeof(int)), *counts = alloc(c, D, sizeof(int)),
      *remaining = alloc(c, D, sizeof(int));
  int *node_caps = alloc(c, D, sizeof(int)),
      *node_offs = alloc(c, D + 1, sizeof(int));
  int base_node = n / D, rem_node = n % D;
  for (int d = 0; d < D; d++) {
    node_caps[d] = base_node + (d < rem_node ? 1 : 0);
    node_offs[d + 1] = node_offs[d] + node_caps[d];
  }
  Pair *order = alloc(c, n, sizeof(Pair));
  for (int j = 0; j < n; j++) {
    int d = node_owner[j];
    if (d < 0 || d >= D || counts[d] >= node_caps[d])
      fail(c, "invalid fixed node partition");
    node_jobs[node_offs[d] + counts[d]++] = j;
  }
  int prefix_stride = base_node + (rem_node ? 1 : 0) + 1;
  double *prefix = alloc(c, (size_t)D * (size_t)prefix_stride, sizeof(double));
  int cur_rank_off = 0;
  for (int d = 0; d < D; d++) {
    if (counts[d] != node_caps[d])
      fail(c, "invalid fixed node partition");
    stages[d] = stage_new(c, node_jobs + node_offs[d], node_caps[d], L, 0,
                          c->intra, c->cross);
    for (int l = 0; l < L; l++) {
      int r = d * L + l;
      c->rank_caps[r] = stages[d]->caps[l];
      c->rank_offs[r] = cur_rank_off;
      cur_rank_off += c->rank_caps[r];
    }
    remaining[d] = node_caps[d];
  }
  if (!c->work_order) {
    for (int j = 0; j < n; j++)
      order[j] = (Pair){c->w[j], j};
    pair_sort(order, n);
    c->work_order = alloc(c, n, sizeof(int));
    for (int i = 0; i < n; i++)
      c->work_order[i] = order[i].id;
  }
  memset(counts, 0, (size_t)D * sizeof(int));
  for (int i = 0; i < n; i++) {
    int j = c->work_order[i], d = node_owner[j], k = counts[d]++;
    double *low = prefix + (size_t)d * prefix_stride;
    low[k + 1] = low[k] + c->w[j];
  }
  int used = 0;
  for (int end = n; end > 0;) {
    int first = end - 1;
    while (first > 0 &&
           c->w[c->work_order[first - 1]] == c->w[c->work_order[end - 1]])
      first--;
    for (int i = first; i < end; i++) {
      int j = c->work_order[i];
      order[used++] = (Pair){-c->w[j], j};
    }
    end = first;
  }
  timings[3] = seconds() - start;
  start = seconds();
  for (int at = 0; at < n; at++) {
    int job = order[at].id, d = node_owner[job];
    Stage *s = stages[d];
    int ns = --remaining[d];
    s->supply_cutoff = ns;
    double *low = prefix + (size_t)d * prefix_stride;
    for (int r = 0; r < L; r++) {
      s->peaks[r] = 0;
      s->totals[r] = 0;
    }
    s->all_scores = 1;
    pending_scores(s, job, ns, low, low, -1);
    s->all_scores = 0;
    double best = INFINITY;
    for (int r = 0; r < L; r++)
      if (s->counts[r] < s->caps[r])
        best = MIN2(best, s->scores[r]);
    placement_prepare(g, job, d, s->scores, best);
    int winner = -1;
    RankPlacementKey chosen = {0};
    for (int r = 0; r < L; r++)
      if (s->counts[r] < s->caps[r] && s->scores[r] == best) {
        RankPlacementKey key = placement_probe(g, job, d, r, D);
        if (winner < 0 || placement_key_cmp(&key, &chosen) < 0) {
          winner = r;
          chosen = key;
        }
      }
    if (winner < 0)
      fail(c, "no Hybrid rank destination");
    int dst = d * L + winner;
    g->traffic[dst] += g->cross_total;
    if (g->cross_nodes) {
      uint64_t nodes = g->cross_nodes[job];
      while (nodes) {
        int node = __builtin_ctzll(nodes);
        nodes &= nodes - 1;
        g->traffic[R + node * L + winner] +=
            g->cross_length >= 0 ? g->cross_length : g->current_cross[node];
      }
    } else
      for (int node = 0; node < D; node++)
        g->traffic[R + node * L + winner] += g->current_cross[node];
    for (int i = 0; i < g->owned_node_count; i++) {
      int node = g->owned_nodes[i];
      g->traffic[2 * R + node * L + winner] +=
          g->owned_totals[node] - g->owned[node * L + winner];
    }
    for (int lane = 0; lane < L; lane++)
      g->traffic[2 * R + d * L + lane] +=
          g->incoming[(size_t)winner * L + lane];
    g->traffic[3 * R + dst] += g->incoming_total[winner];
    g->receive_values[dst] += g->incoming_total[winner];
    g->total += 2 * ((long double)g->cross_total + g->recv_total[winner] +
                     g->incoming_total[winner]);
    if (g->owned_use_nodes) {
#if defined(__x86_64__) && defined(__GNUC__)
      if (__builtin_cpu_supports("avx512f")) {
        commit_owned_nodes_avx512(g, R, winner);
      } else
#endif
      {
        int64_t u = g->owned_unit;
        unsigned keep = ~(1u << winner);
        for (int i = 0; i < g->owned_node_count; i++) {
          unsigned m = g->owned_masks[i] & keep;
          int base_r = g->owned_nodes[i] * 8;
          while (m) {
            int lane = __builtin_ctz(m);
            m &= m - 1;
            int r = base_r + lane;
            g->traffic[3 * R + r] += u;
            g->receive_values[r] += u;
          }
        }
      }
    } else {
      for (int i = 0; i < g->owned_count; i++) {
        int r = g->owned_ranks[i];
        if (((L & (L - 1)) == 0 ? (r & (L - 1)) : r % L) != winner) {
          g->traffic[3 * R + r] += g->owned[r];
          g->receive_values[r] += g->owned[r];
        }
      }
    }
    g->cross_peak = chosen.cross_peak;
    g->intra_peak = chosen.intra_peak;
    g->square = chosen.square;
    g->owner[job] = dst;
    if (c->need_bits) {
      int words = (c->np + 63) / 64, shift = c->need_shift[job] / 64;
      uint64_t *seen = g->rank_needed + (size_t)dst * words;
      if (g->ref_nodes) {
        int dst_node = dst >> 3;
        uint64_t mask_below = (UINT64_C(1) << dst_node) - 1;
        unsigned char lane_bit = (unsigned char)(1u << (dst & 7));
        const uint64_t *ref_nodes = g->ref_nodes;
        const int64_t *ref_offsets = g->ref_offsets;
        unsigned char *ref_lanes = g->ref_lanes;
        for (int64_t w = c->noff[job]; w < c->noff[job + 1]; w++) {
          int word = shift + (int)(w - c->noff[job]);
          uint64_t bits = c->need_bits[w] & ~seen[word];
          seen[word] |= c->need_bits[w];
          while (bits) {
            int p = word * 64 + __builtin_ctzll(bits);
            uint64_t lower = ref_nodes[p] & mask_below;
            ref_lanes[ref_offsets[p] + __builtin_popcountll(lower)] |= lane_bit;
            bits &= bits - 1;
          }
        }
      } else
        for (int64_t w = c->noff[job]; w < c->noff[job + 1]; w++) {
          int word = shift + (int)(w - c->noff[job]);
          uint64_t bits = c->need_bits[w] & ~seen[word];
          seen[word] |= c->need_bits[w];
          while (bits) {
            int p = word * 64 + __builtin_ctzll(bits);
            placement_mark(g, p, dst, (R + 63) / 64);
            bits &= bits - 1;
          }
        }
      for (int64_t e = c->ooff[job]; e < c->ooff[job + 1]; e++) {
        int p = c->opieces[e];
        g->assigned[p / 64] |= UINT64_C(1) << (p % 64);
      }
    } else {
      int need_count;
      const int *needs = needed_pieces(c, job, &need_count);
      for (int i = 0; i < need_count; i++)
        placement_mark(g, needs[i], dst, (R + 63) / 64);
    }
    parts[c->rank_offs[dst] + s->counts[winner]] = job;
    s->counts[winner]++;
    s->loads[winner] += c->w[job];
    s->maximum_load = MAX2(s->maximum_load, s->loads[winner]);
    if (s->counts[winner] == s->caps[winner] && s->loads[winner] != s->target)
      s->full_bad = 1;
    if (s->dirty_order == -1)
      s->dirty_order = winner;
    else if (s->dirty_order != winner)
      s->dirty_order = -2;
  }
  for (int r = 0; r < R; r++) {
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    for (int i = 1; i < cap; i++) {
      int job = parts[off + i], j = i;
      while (j > 0 && parts[off + j - 1] > job) {
        parts[off + j] = parts[off + j - 1];
        j--;
      }
      parts[off + j] = job;
    }
  }
  timings[4] = seconds() - start;
  if (g->rank_needed) {
    c->placed_need = g->rank_needed;
    g->rank_needed = NULL;
    c->placed_owner = g->owner;
    g->owner = NULL;
    c->placed_traffic = g->traffic;
    g->traffic = NULL;
  }
  for (int d = 0; d < D; d++)
    stage_free(stages[d]);
  release(c, node_caps);
  release(c, node_offs);
  release(c, stages);
  release(c, node_jobs);
  release(c, counts);
  release(c, remaining);
  release(c, order);
  release(c, prefix);
  release(c, g->rank_needed);
  release(c, g->assigned);
  release(c, g->cross_index);
  release(c, g->ref_offsets);
  release(c, g->ref_lanes);
  release(c, g->owner);
  release(c, g->refs);
  release(c, g->job_cross);
  release(c, g->cross_nodes);
  release(c, g->traffic);
  release(c, g->incoming_total);
  release(c, g->receive_values);
  release(c, g->owned);
  release(c, g->owned_ranks);
  release(c, g->owned_masks);
  release(c, g->owned_nodes);
  release(c, g->owned_totals);
  release(c, g->incoming);
  release(c, g->recv_square);
  release(c, g->recv_total);
  release(c, g->recv_peak);
}

/* Private binding ABI. Consumer bitsets use little-endian uint64 CSR words. */
int ma_hierarchical_abi(void) { return 3; }
static int solve_impl(int n, int ranks, int domain, const double *w, int np,
                      const int32_t *powner, const int64_t *plen,
                      const int64_t *bitoff, const uint64_t *bits, int ng,
                      const int64_t *goff, const int32_t *groupjobs,
                      const int32_t *supplyorder, int rounds, double threshold,
                      double intra, double cross, int32_t *parts,
                      int32_t *part_offsets, double *timings, char *error,
                      int error_size, const int32_t *shifts,
                      const int32_t *direct_first,
                      const int32_t *direct_count) {
  if (error && error_size > 0)
    error[0] = 0;
  if (n < 1 || ranks < 1 || domain < 1 || ranks % domain || np < 0 || ng < 0 ||
      rounds < 0) {
    if (error && error_size > 0)
      snprintf(error, (size_t)error_size, "invalid native dispatch dimensions");
    return 1;
  }
  Context *c = calloc(1, sizeof(Context));
  if (!c) {
    if (error && error_size > 0)
      snprintf(error, (size_t)error_size, "native context allocation failed");
    return 1;
  }
  c->n = n;
  c->ranks = ranks;
  c->domain = domain;
  c->w = w;
  c->np = np;
  c->powner = powner;
  c->plen = plen;
  c->ng = ng;
  c->goff = goff;
  c->groupjobs = groupjobs;
  c->supplyorder = supplyorder;
  c->rounds = rounds;
  c->threshold = threshold;
  c->intra = intra;
  c->cross = cross;
  c->error = error;
  c->error_size = error_size;
  if (setjmp(c->failure)) {
    cleanup(c);
    free(c);
    return 1;
  }
  double start = seconds(), phase = start;
  int64_t total_tokens = 0;
  int64_t *coff = alloc(c, np + 1, sizeof(int64_t));
  c->ooff = alloc(c, n + 1, sizeof(int64_t));
  c->noff = alloc(c, n + 1, sizeof(int64_t));
  int contiguous = 1;
  int *first_consumer = alloc(c, np, sizeof(int));
  if (direct_first && direct_count) {
    for (int p = 0; p < np; p++) {
      if (powner[p] < 0 || powner[p] >= n || plen[p] < 0)
        fail(c, "invalid native dependency piece");
      if (plen[p] > INT64_MAX / (ranks + (int64_t)1) - total_tokens)
        fail(c, "native hierarchical traffic exceeds int64");
      total_tokens += plen[p];
      c->ooff[powner[p] + 1]++;
      int32_t cnt = direct_count[p];
      first_consumer[p] = direct_first[p];
      coff[p + 1] = coff[p] + cnt;
    }
  } else {
    for (int p = 0; p < np; p++) {
      if (powner[p] < 0 || powner[p] >= n || plen[p] < 0 ||
          bitoff[p + 1] < bitoff[p])
        fail(c, "invalid native dependency piece");
      if (plen[p] > INT64_MAX / (ranks + (int64_t)1) - total_tokens)
        fail(c, "native hierarchical traffic exceeds int64");
      total_tokens += plen[p];
      c->ooff[powner[p] + 1]++;
      int64_t count = 0, first = -1, last = -1;
      for (int64_t k = bitoff[p]; k < bitoff[p + 1]; k++)
        if (bits[k]) {
          int64_t base = (k - bitoff[p]) * 64 + (shifts ? shifts[p] : 0);
          if (first < 0)
            first = base + __builtin_ctzll(bits[k]);
          last = base + 63 - __builtin_clzll(bits[k]);
          count += __builtin_popcountll(bits[k]);
        }
      if (last >= n || first > INT_MAX)
        fail(c, "native dependency job is out of range");
      first_consumer[p] = first < 0 ? 0 : (int)first;
      if (count && count != last - first + 1)
        contiguous = 0;
      coff[p + 1] = coff[p] + count;
    }
  }
  int32_t *consumer = NULL;
  if (contiguous)
    c->first_consumer = first_consumer;
  else {
    release(c, first_consumer);
    consumer = alloc(c, (size_t)coff[np], sizeof(int32_t));
  }
  for (int p = 0; !contiguous && p < np; p++) {
    int64_t at = coff[p];
    for (int64_t k = bitoff[p]; k < bitoff[p + 1]; k++) {
      uint64_t word = bits[k];
      while (word) {
        int bit = __builtin_ctzll(word);
        int64_t job = (k - bitoff[p]) * 64 + bit + (shifts ? shifts[p] : 0);
        if (job >= n)
          fail(c, "native dependency job is out of range");
        consumer[at++] = (int32_t)job;
        if (job != powner[p])
          c->noff[job + 1]++;
        word &= word - 1;
      }
    }
  }
  c->coff = coff;
  c->consumer = consumer;
  index_pieces(c);
  timings[0] = seconds() - phase;
  int *jobs = alloc(c, n, sizeof(int));
  for (int j = 0; j < n; j++) {
    jobs[j] = j;
    if (!isfinite(w[j]) || w[j] < 0)
      fail(c, "invalid native workload");
  }
  c->rank_caps = alloc(c, ranks, sizeof(int));
  c->rank_offs = alloc(c, ranks, sizeof(int));
  phase = seconds();
  Stage *nodes = stage_new(c, jobs, n, ranks / domain, domain, cross / domain,
                           cross / domain);
  timings[1] = seconds() - phase;
  phase = seconds();
  stage_place(nodes, 1);
  timings[2] = seconds() - phase;
  int *node_owner = alloc(c, n, sizeof(int));
  memcpy(node_owner, nodes->owner, n * sizeof(int));
  /* Transfer the completed consumer-node bitmap to rank initialization. */
  uint64_t *node_refs = nodes->present;
  nodes->present = NULL;
  stage_free(nodes);
  assign_hybrid_ranks(c, node_owner, node_refs, parts, timings);
  phase = seconds();
  double total = 0, peak = 0;
  for (int j = 0; j < n; j++)
    total += w[j];
  for (int r = 0; r < ranks; r++) {
    double load = 0;
    int off = c->rank_offs[r], cap = c->rank_caps[r];
    for (int i = 0; i < cap; i++)
      load += w[parts[off + i]];
    peak = MAX2(peak, load);
  }
  if (rounds) {
    int refined = 0;
    if (total > 0 && peak / (total / ranks) > threshold) {
      compute_refine(c, parts);
      communication_refine(c, parts);
      refined = 1;
    }
    rail_congestion_repair(c, parts, refined ? NULL : node_refs);
    /* Ensure each rank's partition stays sorted after repair. */
    for (int r = 0; r < ranks; r++) {
      int cap = c->rank_caps[r];
      int *p = parts + c->rank_offs[r];
      for (int i = 1; i < cap; i++) {
        int v = p[i], j = i - 1;
        while (j >= 0 && p[j] > v) {
          p[j + 1] = p[j];
          j--;
        }
        p[j + 1] = v;
      }
    }
  }
  release(c, node_refs);
  if (part_offsets) {
    for (int r = 0; r < ranks; r++)
      part_offsets[r] = c->rank_offs[r];
    part_offsets[ranks] = n;
  }
  timings[5] = seconds() - phase;
  timings[6] = seconds() - start;
  cleanup(c);
  free(c);
  return 0;
}

/* Private Python binding entry. Inputs remain owned by the caller. Workloads
 * and groups are validated before this call; domain divides ranks and n >= 1.
 * parts receives n job IDs laid out according to part_offsets[0..ranks], where
 * rank r owns parts[part_offsets[r]..part_offsets[r+1]). timings contains
 * dependency-index, node-init, node-placement, rank-init, rank-placement,
 * repair and total seconds.
 * Return zero on success, otherwise write an error and release all solve state.
 */
int ma_hierarchical_solve(int n, int ranks, int domain, const double *w, int np,
                          const int32_t *powner, const int64_t *plen,
                          const int64_t *bitoff, const uint64_t *bits, int ng,
                          const int64_t *goff, const int32_t *groupjobs,
                          const int32_t *supplyorder, int rounds,
                          double threshold, double intra, double cross,
                          int32_t *parts, int32_t *part_offsets,
                          double *timings, char *error, int error_size,
                          const int32_t *shifts) {
  return solve_impl(n, ranks, domain, w, np, powner, plen, bitoff, bits, ng,
                    goff, groupjobs, supplyorder, rounds, threshold, intra,
                    cross, parts, part_offsets, timings, error, error_size,
                    shifts, NULL, NULL);
}
/* Geometry preparation: sweep half-open intervals into compact owner/consumer
 * records in coordinate order. No mutable process-global state. */
typedef struct {
  int64_t position;
  int job;
  /* Input ordinal, followed by ownership and start/end bits. */
  uint32_t flags;
} SweepEvent;
typedef struct {
  int count;
  int32_t *owners, *shifts;
  int64_t *lengths, *offsets;
  uint64_t *bits;
} DependencySweep;
static int sweep_event_cmp(const void *pa, const void *pb) {
  const SweepEvent *a = pa, *b = pb;
  if (a->position != b->position)
    return a->position < b->position ? -1 : 1;
  if ((a->flags & 1) != (b->flags & 1))
    return (a->flags & 1) < (b->flags & 1) ? -1 : 1;
  return ((a->flags >> 2) > (b->flags >> 2)) -
         ((a->flags >> 2) < (b->flags >> 2));
}
void ma_dependency_free(DependencySweep *out) {
  if (!out)
    return;
  free(out->owners);
  free(out->shifts);
  free(out->lengths);
  free(out->offsets);
  free(out->bits);
  free(out);
}
static int coalesce_sweep(DependencySweep *out) {
  int ordered = 1, run = 0;
  for (int p = 0; p < out->count; p++) {
    if (p && out->owners[p] < out->owners[p - 1]) {
      ordered = 0;
      break;
    }
    run = p && out->owners[p] == out->owners[p - 1] ? run + 1 : 1;
    if (run > 8) {
      ordered = 0;
      break;
    }
  }
  size_t cap = 1;
  while (!ordered && cap < (size_t)out->count * 2 + 1)
    cap *= 2;
  int *table = ordered ? NULL : calloc(cap, sizeof(int));
  if (!ordered && !table)
    return 0;
  int count = 0, group_start = 0, last_owner = -1;
  int64_t read = 0, used = 0;
  for (int p = 0; p < out->count; p++) {
    int64_t end = out->offsets[p + 1], words = end - read;
    int owner = out->owners[p], shift = out->shifts[p];
    int64_t length = out->lengths[p];
    int match = -1;
    size_t slot = 0;
    if (ordered) {
      if (owner != last_owner) {
        group_start = count;
        last_owner = owner;
      }
      for (int q = group_start; q < count; q++)
        if (out->shifts[q] == shift &&
            out->offsets[q + 1] - out->offsets[q] == words &&
            !memcmp(out->bits + out->offsets[q], out->bits + read,
                    (size_t)words * sizeof(uint64_t))) {
          match = q;
          break;
        }
    } else {
      uint64_t hash = (uint64_t)owner * UINT64_C(0x9e3779b97f4a7c15) + shift;
      for (int64_t k = read; k < end; k++)
        hash = (hash ^ out->bits[k]) * UINT64_C(1099511628211);
      slot = hash & (cap - 1);
      while (table[slot]) {
        int q = table[slot] - 1;
        if (out->owners[q] == owner && out->shifts[q] == shift &&
            out->offsets[q + 1] - out->offsets[q] == words &&
            !memcmp(out->bits + out->offsets[q], out->bits + read,
                    (size_t)words * sizeof(uint64_t))) {
          match = q;
          break;
        }
        slot = (slot + 1) & (cap - 1);
      }
    }
    if (match >= 0)
      out->lengths[match] += length;
    else {
      memmove(out->bits + used, out->bits + read,
              (size_t)words * sizeof(uint64_t));
      out->owners[count] = owner;
      out->shifts[count] = shift;
      out->lengths[count] = length;
      out->offsets[count] = used;
      used += words;
      out->offsets[++count] = used;
      if (table)
        table[slot] = count;
    }
    read = end;
  }
  out->count = count;
  free(table);
  return 1;
}
DependencySweep *ma_dependency_sweep(int jobs, int ranges,
                                     const int64_t *starts, const int64_t *ends,
                                     const int32_t *ids, const int32_t *owned,
                                     char *error, int error_size) {
  const char *message = "native dependency allocation failed";
  DependencySweep *out = NULL;
  SweepEvent *events = NULL;
  uint64_t *current = NULL;
  unsigned char *owners = NULL;
  if (jobs < 1 || ranges < 0 || ranges > (INT_MAX - 1) / 2) {
    message = "invalid native dependency dimensions";
    goto failed;
  }
  int ne = 2 * ranges;
  out = calloc(1, sizeof(*out));
  events = calloc((size_t)ne + 1, sizeof(*events));
  current = calloc(((size_t)jobs + 63) / 64, sizeof(*current));
  owners = calloc((size_t)jobs, 1);
  if (!out || !events || !current || !owners)
    goto failed;
  out->owners = calloc((size_t)ne + 1, sizeof(*out->owners));
  out->shifts = calloc((size_t)ne + 1, sizeof(*out->shifts));
  out->lengths = calloc((size_t)ne + 1, sizeof(*out->lengths));
  out->offsets = calloc((size_t)ne + 2, sizeof(*out->offsets));
  if (!out->owners || !out->shifts || !out->lengths || !out->offsets)
    goto failed;
  for (int i = 0; i < ranges; i++) {
    if (starts[i] < 0 || ends[i] <= starts[i] || ids[i] < 0 || ids[i] >= jobs ||
        (owned[i] != 0 && owned[i] != 1)) {
      message = "invalid native dependency interval";
      goto failed;
    }
    events[2 * i] = (SweepEvent){starts[i], ids[i],
                                 ((uint32_t)i << 2) | (owned[i] << 1) | 1};
    events[2 * i + 1] =
        (SweepEvent){ends[i], ids[i], ((uint32_t)i << 2) | (owned[i] << 1)};
  }
  if (ne < 1024)
    qsort(events, ne, sizeof(*events), sweep_event_cmp);
  else {
    /* Stable radix order matches (position, end-before-start, input ordinal).
     */
    SweepEvent *scratch = malloc((size_t)ne * sizeof(*scratch));
    if (!scratch)
      goto failed;
    SweepEvent *src = events, *dst = scratch;
    uint64_t used = 0;
    for (int i = 0; i < ne; i++)
      used |= ((uint64_t)src[i].position << 1) | (src[i].flags & 1);
    for (int shift = 0; shift < 64 && (used >> shift); shift += 11) {
      int counts[2048] = {0}, at = 0;
      for (int i = 0; i < ne; i++) {
        uint64_t key = ((uint64_t)src[i].position << 1) | (src[i].flags & 1);
        counts[(key >> shift) & 2047]++;
      }
      for (int i = 0; i < 2048; i++) {
        int n = counts[i];
        counts[i] = at;
        at += n;
      }
      for (int i = 0; i < ne; i++) {
        uint64_t key = ((uint64_t)src[i].position << 1) | (src[i].flags & 1);
        dst[counts[(key >> shift) & 2047]++] = src[i];
      }
      SweepEvent *tmp = src;
      src = dst;
      dst = tmp;
    }
    if (src != events)
      memcpy(events, src, (size_t)ne * sizeof(*events));
    free(scratch);
  }
  int owner_count = 0, owner_id = 0, words = 0, first = INT_MAX;
  size_t used = 0, capacity = 0;
  for (int at = 0; at < ne;) {
    int end = at + 1;
    while (end < ne && events[end].position == events[at].position)
      end++;
    /* The final endpoint has no interval following it. */
    if (end == ne)
      break;
    for (int i = at; i < end; i++) {
      SweepEvent e = events[i];
      if (e.flags & 2) {
        if (e.flags & 1) {
          if (!owners[e.job]) {
            owners[e.job] = 1;
            owner_count++;
            owner_id ^= e.job;
          }
        } else {
          if (!owners[e.job]) {
            message = "invalid token ownership endpoint";
            goto failed;
          }
          owners[e.job] = 0;
          owner_count--;
          owner_id ^= e.job;
        }
      } else {
        int word = e.job / 64;
        uint64_t mask = UINT64_C(1) << (e.job % 64);
        if (e.flags & 1) {
          current[word] |= mask;
          words = MAX2(words, word + 1);
          first = MIN2(first, word);
        } else
          current[word] &= ~mask;
      }
    }
    while (words && !current[words - 1])
      words--;
    if (!words)
      first = INT_MAX;
    else
      while (first < words && !current[first])
        first++;
    if (owner_count > 1) {
      message = "token ownership ranges must not overlap";
      goto failed;
    }
    if (words && !owner_count) {
      message = "required KV tokens have no owning job";
      goto failed;
    }
    if (words && owner_count) {
      int kept = words - first;
      size_t need = used + (size_t)kept;
      if (need > SIZE_MAX / sizeof(uint64_t) || need > INT64_MAX) {
        message = "native dependency bitset size overflow";
        goto failed;
      }
      if (need > capacity) {
        size_t next = capacity ? capacity : 1024;
        while (next < need && next <= SIZE_MAX / sizeof(uint64_t) / 2)
          next *= 2;
        if (next < need)
          next = need;
        uint64_t *grown = realloc(out->bits, next * sizeof(uint64_t));
        if (!grown)
          goto failed;
        out->bits = grown;
        capacity = next;
      }
      memcpy(out->bits + used, current + first, kept * sizeof(uint64_t));
      out->shifts[out->count] = first * 64;
      out->owners[out->count] = owner_id;
      out->lengths[out->count] = events[end].position - events[at].position;
      used = need;
      out->offsets[++out->count] = (int64_t)used;
    }
    at = end;
  }
  if (!coalesce_sweep(out))
    goto failed;
  free(events);
  free(current);
  free(owners);
  return out;
failed:
  if (error && error_size > 0)
    snprintf(error, (size_t)error_size, "%s", message);
  free(events);
  free(current);
  free(owners);
  ma_dependency_free(out);
  return NULL;
}

static double workload_double(PyObject *value) {
  if (PyLong_CheckExact(value))
    return PyLong_AsDouble(value);
  if (PyFloat_CheckExact(value))
    return PyFloat_AS_DOUBLE(value);
  return PyFloat_AsDouble(value);
}
/* Integer workloads with exact sums use native grouping and stable key order.
 */
typedef struct {
  int kind, count, supply_count, start, supply_start;
  int64_t label;
  double weight, supply_weight;
} PyGroup;
typedef struct {
  double value;
  int kind, group;
  int64_t label;
} PyGroupOrder;
static int py_group_cmp(const void *pa, const void *pb) {
  const PyGroupOrder *a = pa, *b = pb;
  if (a->value != b->value)
    return a->value < b->value ? -1 : 1;
  if (a->kind != b->kind)
    return a->kind < b->kind ? -1 : 1;
  return (a->label > b->label) - (a->label < b->label);
}
static PyObject *prepare_groups_py(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *jobs, *weights, *affinity_type, *dict_type;
  if (!PyArg_ParseTuple(args, "OOOO", &jobs, &weights, &affinity_type,
                        &dict_type))
    return NULL;
  if (!PyList_Check(jobs) || !PyList_Check(weights) ||
      PyList_GET_SIZE(jobs) != PyList_GET_SIZE(weights)) {
    PyErr_SetString(PyExc_TypeError,
                    "jobs and workloads must be matching lists");
    return NULL;
  }
  Py_ssize_t length = PyList_GET_SIZE(jobs);
  if (length > INT_MAX)
    Py_RETURN_NONE;
  int n = (int)length;
  double total = 0;
  for (int j = 0; j < n; j++) {
    PyObject *obj = PyList_GET_ITEM(weights, j);
    if (!PyLong_CheckExact(obj) && !PyFloat_CheckExact(obj))
      Py_RETURN_NONE;
    double w = workload_double(obj);
    if (PyErr_Occurred())
      return NULL;
    if (!isfinite(w) || w < 0 || w != floor(w))
      Py_RETURN_NONE;
    total += w;
    if (total > 9007199254740992.0)
      Py_RETURN_NONE;
  }
  Context *c = calloc(1, sizeof(Context));
  if (!c)
    return PyErr_NoMemory();
  PyObject *volatile dicts = NULL, *volatile map = NULL,
                     *volatile out_groups = NULL, *volatile out_order = NULL,
                     *volatile result = NULL, *volatile affinity_name = NULL,
                     *volatile labels_name = NULL;
  if (setjmp(c->failure)) {
    PyErr_NoMemory();
    goto done;
  }
  dicts = PyList_New(n);
  map = PyDict_New();
  affinity_name = PyUnicode_InternFromString("affinity");
  labels_name = PyUnicode_InternFromString("sample_id_cnt_dict");
  if (!dicts || !map || !affinity_name || !labels_name)
    goto done;
  size_t max_members = 0;
  for (int j = 0; j < n; j++) {
    PyObject *aff = PyObject_GetAttr(PyList_GET_ITEM(jobs, j), affinity_name);
    if (!aff)
      goto done;
    PyObject *labels;
    if (aff == Py_None) {
      labels = Py_NewRef(Py_None);
    } else {
      int valid = PyObject_IsInstance(aff, affinity_type);
      if (valid <= 0) {
        Py_DECREF(aff);
        if (!PyErr_Occurred())
          PyErr_SetString(
              PyExc_TypeError,
              "hierarchical groups require SampleIDAffinity or None");
        goto done;
      }
      labels = PyObject_GetAttr(aff, labels_name);
    }
    Py_DECREF(aff);
    if (!labels)
      goto done;
    PyList_SET_ITEM(dicts, j, labels);
    if (labels != Py_None && !PyDict_CheckExact(labels) &&
        !Py_IS_TYPE(labels, (PyTypeObject *)dict_type)) {
      result = Py_NewRef(Py_None);
      goto done;
    }
    max_members += labels == Py_None ? 1 : MAX2(1, PyDict_Size(labels));
    if (max_members > INT_MAX) {
      result = Py_NewRef(Py_None);
      goto done;
    }
  }
  PyGroup *groups = alloc(c, max_members, sizeof(PyGroup));
  int *member_groups = alloc(c, max_members, sizeof(int)),
      *member_jobs = alloc(c, max_members, sizeof(int));
  int *primary = alloc(c, n, sizeof(int));
  double *work = alloc(c, n, sizeof(double));
  int ng = 0, nm = 0, last_group = -1;
  int64_t last_label = 0;
  for (int j = 0; j < n; j++) {
    work[j] = workload_double(PyList_GET_ITEM(weights, j));
    PyObject *labels = PyList_GET_ITEM(dicts, j);
    if (labels == Py_None || !PyDict_Size(labels)) {
      int g = ng++;
      groups[g].kind = 0;
      groups[g].label = j;
      groups[g].count = 1;
      groups[g].weight = work[j];
      member_groups[nm] = g;
      member_jobs[nm++] = j;
      primary[j] = g;
    } else {
      Py_ssize_t at = 0;
      PyObject *label, *count;
      int64_t best = 0;
      int selected = -1;
      while (PyDict_Next(labels, &at, &label, &count)) {
        if (!PyLong_CheckExact(label) || !PyLong_CheckExact(count)) {
          result = Py_NewRef(Py_None);
          goto done;
        }
        int overflow = 0;
        int64_t key = PyLong_AsLongLongAndOverflow(label, &overflow);
        if (overflow) {
          result = Py_NewRef(Py_None);
          goto done;
        }
        int64_t cnt = PyLong_AsLongLongAndOverflow(count, &overflow);
        if (overflow) {
          result = Py_NewRef(Py_None);
          goto done;
        }
        int g;
        if (last_group >= 0 && key == last_label)
          g = last_group;
        else {
          PyObject *found = PyDict_GetItemWithError(map, label);
          if (found)
            g = (int)PyLong_AsLong(found);
          else {
            if (PyErr_Occurred())
              goto done;
            g = ng++;
            groups[g].kind = 1;
            groups[g].label = key;
            PyObject *id = PyLong_FromLong(g);
            if (!id)
              goto done;
            int status = PyDict_SetItem(map, label, id);
            Py_DECREF(id);
            if (status < 0)
              goto done;
          }
          last_group = g;
          last_label = key;
        }
        groups[g].count++;
        groups[g].weight += work[j];
        member_groups[nm] = g;
        member_jobs[nm++] = j;
        if (selected < 0 || cnt > best) {
          selected = g;
          best = cnt;
        }
      }
      primary[j] = selected;
    }
    groups[primary[j]].supply_count++;
    groups[primary[j]].supply_weight += work[j];
  }
  int *group_jobs = alloc(c, nm, sizeof(int)),
      *supply_jobs = alloc(c, n, sizeof(int));
  int *cursor = alloc(c, ng, sizeof(int)),
      *supply_cursor = alloc(c, ng, sizeof(int));
  int start = 0, supply_start = 0;
  for (int g = 0; g < ng; g++) {
    groups[g].start = cursor[g] = start;
    start += groups[g].count;
    groups[g].supply_start = supply_cursor[g] = supply_start;
    supply_start += groups[g].supply_count;
  }
  for (int i = 0; i < nm; i++)
    group_jobs[cursor[member_groups[i]]++] = member_jobs[i];
  for (int j = 0; j < n; j++)
    supply_jobs[supply_cursor[primary[j]]++] = j;
  PyGroupOrder *order = alloc(c, ng, sizeof(PyGroupOrder));
  Pair *pairs = alloc(c, MAX2(n, ng), sizeof(Pair));
  int ordered_keys = 1;
  for (int g = 1; g < ng; g++)
    if (groups[g].kind < groups[g - 1].kind ||
        (groups[g].kind == groups[g - 1].kind &&
         groups[g].label < groups[g - 1].label)) {
      ordered_keys = 0;
      break;
    }
  for (int g = 0; g < ng; g++)
    order[g] =
        (PyGroupOrder){-groups[g].weight, groups[g].kind, g, groups[g].label};
  if (ordered_keys) {
    for (int i = 0; i < ng; i++)
      pairs[i] = (Pair){order[i].value, order[i].group};
    pair_sort(pairs, ng);
    for (int i = 0; i < ng; i++)
      order[i].group = pairs[i].id;
  } else
    qsort(order, ng, sizeof(PyGroupOrder), py_group_cmp);
  {
    out_groups = PyTuple_New(2);
    if (!out_groups)
      goto done;
    PyObject *offsets =
        PyBytes_FromStringAndSize(NULL, ((Py_ssize_t)ng + 1) * sizeof(int64_t));
    if (!offsets)
      goto done;
    PyTuple_SET_ITEM(out_groups, 0, offsets);
    PyObject *members =
        PyBytes_FromStringAndSize(NULL, (Py_ssize_t)nm * sizeof(int32_t));
    if (!members)
      goto done;
    PyTuple_SET_ITEM(out_groups, 1, members);
    out_order =
        PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * sizeof(int32_t));
    if (!out_order)
      goto done;
    int64_t at = 0;
    for (int i = 0; i < ng; i++) {
      PyGroup *g = groups + order[i].group;
      memcpy(PyBytes_AS_STRING(offsets) + (size_t)i * sizeof(int64_t), &at,
             sizeof(at));
      memcpy(PyBytes_AS_STRING(members) + (size_t)at * sizeof(int32_t),
             group_jobs + g->start, g->count * sizeof(int32_t));
      at += g->count;
    }
    memcpy(PyBytes_AS_STRING(offsets) + (size_t)ng * sizeof(int64_t), &at,
           sizeof(at));
  }
  int ns = 0;
  for (int g = 0; g < ng; g++)
    if (groups[g].supply_count)
      order[ns++] =
          (PyGroupOrder){groups[g].supply_weight / groups[g].supply_count,
                         groups[g].kind, g, groups[g].label};
  if (ordered_keys) {
    for (int i = 0; i < ns; i++)
      pairs[i] = (Pair){order[i].value, order[i].group};
    pair_sort(pairs, ns);
    for (int i = 0; i < ns; i++)
      order[i].group = pairs[i].id;
  } else
    qsort(order, ns, sizeof(PyGroupOrder), py_group_cmp);
  int out = 0;
  for (int i = 0; i < ns; i++) {
    PyGroup *g = groups + order[i].group;
    for (int k = 0; k < g->supply_count; k++) {
      int job = supply_jobs[g->supply_start + k];
      pairs[k] = (Pair){work[job], job};
    }
    pair_sort(pairs, g->supply_count);
    for (int k = 0; k < g->supply_count; k++) {
      {
        int32_t id = pairs[k].id;
        memcpy(PyBytes_AS_STRING(out_order) + (size_t)out++ * sizeof(id), &id,
               sizeof(id));
      }
    }
  }
  result = PyTuple_Pack(2, out_groups, out_order);
done:
  cleanup(c);
  free(c);
  Py_XDECREF(affinity_name);
  Py_XDECREF(labels_name);
  Py_XDECREF(dicts);
  Py_XDECREF(map);
  Py_XDECREF(out_groups);
  Py_XDECREF(out_order);
  return result;
}
/* Convert immutable range descriptions without per-element Python array calls.
 */
static PyObject *prepare_dependencies_py(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *specs_arg, *specs = NULL, *ranges = NULL, *start_name = NULL,
                       *end_name = NULL;
  PyObject *result = NULL, *owned_name = NULL, *required_name = NULL;
  int jobs, equal_tokens = 0;
  uint64_t expected_tokens = 0;
  int64_t *starts = NULL, *ends = NULL;
  int32_t *ids = NULL, *owned = NULL;
  if (!PyArg_ParseTuple(args, "iO|p", &jobs, &specs_arg, &equal_tokens))
    return NULL;
  specs = PySequence_Fast(specs_arg, "attention specs must be a sequence");
  if (!specs)
    goto done;
  Py_ssize_t ns = PySequence_Fast_GET_SIZE(specs);
  if (jobs < 1 || ns != jobs) {
    PyErr_SetString(PyExc_ValueError, "attention specs must match jobs");
    goto done;
  }
  start_name = PyUnicode_InternFromString("start");
  end_name = PyUnicode_InternFromString("end");
  owned_name = PyUnicode_InternFromString("token_ranges");
  required_name = PyUnicode_InternFromString("required_kv_ranges");
  if (!start_name || !end_name || !owned_name || !required_name)
    goto done;
  size_t capacity = MIN2((size_t)3 * ns + 1, (size_t)(INT_MAX - 2) / 2);
  starts = malloc(capacity * sizeof(*starts));
  ends = malloc(capacity * sizeof(*ends));
  ids = malloc(capacity * sizeof(*ids));
  owned = malloc(capacity * sizeof(*owned));
  if (!starts || !ends || !ids || !owned) {
    PyErr_NoMemory();
    goto done;
  }
  int n = 0;
  for (Py_ssize_t j = 0; j < ns; j++) {
    uint64_t tokens = 0;
    for (int k = 0; k < 2; k++) {
      PyObject *obj = PyObject_GetAttr(PySequence_Fast_GET_ITEM(specs, j),
                                       k ? required_name : owned_name);
      if (!obj)
        goto done;
      ranges = PySequence_Fast(obj, "attention ranges must be a sequence");
      Py_DECREF(obj);
      if (!ranges)
        goto done;
      PyObject *seq = ranges;
      size_t needed = (size_t)n + PySequence_Fast_GET_SIZE(seq);
      if (needed > (INT_MAX - 2) / 2) {
        PyErr_SetString(PyExc_ValueError,
                        "native dependency dimensions exceed int32");
        goto done;
      }
      if (needed > capacity) {
        capacity = MAX2(needed, MIN2(capacity * 2, (size_t)(INT_MAX - 2) / 2));
#define GROW(field)                                                            \
  do {                                                                         \
    void *next = realloc(field, capacity * sizeof(*field));                    \
    if (!next) {                                                               \
      PyErr_NoMemory();                                                        \
      goto done;                                                               \
    }                                                                          \
    field = next;                                                              \
  } while (0)
        GROW(starts);
        GROW(ends);
        GROW(ids);
        GROW(owned);
#undef GROW
      }
      for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); i++) {
        PyObject *interval = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *start = PyObject_GetAttr(interval, start_name);
        if (!start)
          goto done;
        PyObject *end = PyObject_GetAttr(interval, end_name);
        if (!end) {
          Py_DECREF(start);
          goto done;
        }
        int64_t a, b;
        if (PyLong_CheckExact(start) && PyLong_CheckExact(end)) {
          int overflow_a = 0, overflow_b = 0;
          a = PyLong_AsLongLongAndOverflow(start, &overflow_a);
          b = PyLong_AsLongLongAndOverflow(end, &overflow_b);
          if (overflow_a || overflow_b) {
            int equal = PyObject_RichCompareBool(start, end, Py_EQ);
            Py_DECREF(start);
            Py_DECREF(end);
            if (equal > 0)
              continue;
            if (equal < 0)
              goto done;
            goto coordinate_error;
          }
          Py_DECREF(start);
          Py_DECREF(end);
          if (a == b)
            continue;
        } else {
          int equal = PyObject_RichCompareBool(start, end, Py_EQ);
          if (equal) {
            Py_DECREF(start);
            Py_DECREF(end);
            if (equal < 0)
              goto done;
            continue;
          }
          a = PyLong_AsLongLong(start);
          Py_DECREF(start);
          if (PyErr_Occurred()) {
            Py_DECREF(end);
            goto coordinate_error;
          }
          b = PyLong_AsLongLong(end);
          Py_DECREF(end);
          if (PyErr_Occurred())
            goto coordinate_error;
        }
        if (a < 0)
          goto coordinate_error;
        if (equal_tokens && !k) {
          if (b < a || (uint64_t)(b - a) > INT64_MAX - tokens)
            goto token_error;
          tokens += (uint64_t)(b - a);
        }
        starts[n] = a;
        ends[n] = b;
        ids[n] = (int32_t)j;
        owned[n] = !k;
        n++;
      }
      Py_CLEAR(ranges);
    }
    if (equal_tokens) {
      if (!tokens || (j && tokens != expected_tokens))
        goto token_error;
      expected_tokens = tokens;
    }
  }
  char error[1024];
  DependencySweep *out;
  Py_BEGIN_ALLOW_THREADS out = ma_dependency_sweep(jobs, n, starts, ends, ids,
                                                   owned, error, sizeof(error));
  Py_END_ALLOW_THREADS if (!out) {
    PyErr_SetString(strstr(error, "allocation") ? PyExc_MemoryError
                                                : PyExc_ValueError,
                    error);
    goto done;
  }
  result = PyLong_FromVoidPtr(out);
  if (!result)
    ma_dependency_free(out);
  goto done;
token_error:
  PyErr_SetString(
      PyExc_ValueError,
      "hierarchical dispatch requires equal positive token counts per job");
  goto done;
coordinate_error:
  if (!PyErr_Occurred() || PyErr_ExceptionMatches(PyExc_OverflowError))
    PyErr_SetString(PyExc_ValueError,
                    "token coordinates must fit non-negative int64");
done:
  free(starts);
  free(ends);
  free(ids);
  free(owned);
  Py_XDECREF(specs);
  Py_XDECREF(ranges);
  Py_XDECREF(start_name);
  Py_XDECREF(end_name);
  Py_XDECREF(owned_name);
  Py_XDECREF(required_name);
  return result;
}

/* Common builtin scalars can be checked while building the workload list. */
static PyObject *prepare_workloads_py(PyObject *self, PyObject *jobs) {
  (void)self;
  if (!PyList_Check(jobs))
    Py_RETURN_NONE;
  Py_ssize_t n = PyList_GET_SIZE(jobs);
  PyObject *weights = PyList_New(n),
           *work_name = PyUnicode_InternFromString("workload"),
           *id_name = PyUnicode_InternFromString("job_id"), *result = NULL;
  if (!weights || !work_name || !id_name)
    goto done;
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *job = PyList_GET_ITEM(jobs, i),
             *work = PyObject_GetAttr(job, work_name);
    if (!work)
      goto done;
    PyList_SET_ITEM(weights, i, work);
    if (!PyLong_CheckExact(work) && !PyFloat_CheckExact(work)) {
      result = Py_NewRef(Py_None);
      goto done;
    }
    double value = workload_double(work);
    if (PyErr_Occurred() || !isfinite(value) || value < 0) {
      PyErr_SetString(PyExc_ValueError,
                      "workloads must be finite and non-negative");
      goto done;
    }
    PyObject *id = PyObject_GetAttr(job, id_name);
    if (!id)
      goto done;
    if (!PyLong_CheckExact(id)) {
      Py_DECREF(id);
      result = Py_NewRef(Py_None);
      goto done;
    }
    Py_ssize_t index = PyLong_AsSsize_t(id);
    Py_DECREF(id);
    if (PyErr_Occurred() || index != i) {
      PyErr_SetString(PyExc_ValueError,
                      "job_id must match the global job index");
      goto done;
    }
  }
  result = Py_NewRef(weights);
done:
  Py_XDECREF(weights);
  Py_XDECREF(work_name);
  Py_XDECREF(id_name);
  return result;
}

/* OPT-S5: Direct C11 entry point for packed-causal dispatch from cu_seqlens.
 * Releases the GIL for chunking, exact causal area computation, affinity group
 * ordering, dependency sweep and hierarchical solve. Avoids all per-chunk
 * Python object allocation (AttnRange/JobAttentionSpec/SampleIDAffinity/DispatchJob)
 * and ctypes marshaling overhead. */
typedef struct {
  int kind;  /* 0 = ("job", id), 1 = ("sample", id) */
  int label;
  int count;
  int start;
  int supply_count;
  int supply_start;
  double weight;
  double supply_weight;
} FastGroup;

static int fast_group_cmp_place(const void *pa, const void *pb) {
  const FastGroup *a = *(const FastGroup *const *)pa;
  const FastGroup *b = *(const FastGroup *const *)pb;
  if (a->weight != b->weight)
    return a->weight > b->weight ? -1 : 1;
  if (a->kind != b->kind)
    return a->kind < b->kind ? -1 : 1;
  return (a->label > b->label) - (a->label < b->label);
}

static int fast_group_cmp_supply(const void *pa, const void *pb) {
  const FastGroup *a = *(const FastGroup *const *)pa;
  const FastGroup *b = *(const FastGroup *const *)pb;
  double ma = a->supply_weight / a->supply_count;
  double mb = b->supply_weight / b->supply_count;
  if (ma != mb)
    return ma < mb ? -1 : 1;
  if (a->kind != b->kind)
    return a->kind < b->kind ? -1 : 1;
  return (a->label > b->label) - (a->label < b->label);
}

static PyObject *solve_causal_from_boundaries_py(PyObject *self,
                                                 PyObject *args) {
  (void)self;
  PyObject *bounds_arg, *bounds_seq = NULL;
  int chunk_size, ranks, domain, rounds;
  int64_t total_tokens_arg = -1;
  double threshold, intra, cross;
  if (!PyArg_ParseTuple(args, "Oiiiiddd|L", &bounds_arg, &chunk_size, &ranks,
                        &domain, &rounds, &threshold, &intra, &cross,
                        &total_tokens_arg))
    return NULL;

  bounds_seq = PySequence_Fast(bounds_arg, "cu_seqlens must be a sequence");
  if (!bounds_seq)
    return NULL;
  Py_ssize_t nb = PySequence_Fast_GET_SIZE(bounds_seq);
  if (nb < 2) {
    Py_DECREF(bounds_seq);
    PyErr_SetString(PyExc_ValueError, "cu_seqlens must contain at least 2 entries");
    return NULL;
  }
  if (chunk_size < 1 || ranks < 1 || domain < 1 || ranks % domain || rounds < 0 ||
      !isfinite(threshold) || threshold < 1.0 || !isfinite(intra) || intra <= 0 ||
      !isfinite(cross) || cross <= 0) {
    Py_DECREF(bounds_seq);
    PyErr_SetString(PyExc_ValueError, "invalid causal dispatch parameters");
    return NULL;
  }

  int64_t *bounds = malloc((size_t)nb * sizeof(int64_t));
  if (!bounds) {
    Py_DECREF(bounds_seq);
    return PyErr_NoMemory();
  }
  for (Py_ssize_t i = 0; i < nb; i++) {
    PyObject *item = PySequence_Fast_GET_ITEM(bounds_seq, i);
    int overflow = 0;
    int64_t v = PyLong_AsLongLongAndOverflow(item, &overflow);
    if (overflow || PyErr_Occurred() || v < 0) {
      free(bounds);
      Py_DECREF(bounds_seq);
      if (!PyErr_Occurred() || PyErr_ExceptionMatches(PyExc_OverflowError))
        PyErr_SetString(PyExc_ValueError, "cu_seqlens entries must be non-negative int64");
      return NULL;
    }
    if (i == 0 && v != 0) {
      free(bounds);
      Py_DECREF(bounds_seq);
      PyErr_SetString(PyExc_ValueError, "cu_seqlens must start at 0");
      return NULL;
    }
    if (i > 0 && v <= bounds[i - 1]) {
      free(bounds);
      Py_DECREF(bounds_seq);
      PyErr_SetString(PyExc_ValueError, "cu_seqlens must be strictly increasing");
      return NULL;
    }
    bounds[i] = v;
  }
  Py_DECREF(bounds_seq);

  int64_t valid_end = bounds[nb - 1];
  int64_t total_tokens = total_tokens_arg >= 0 ? total_tokens_arg : valid_end;
  if (total_tokens < valid_end || total_tokens == 0 ||
      total_tokens % chunk_size != 0) {
    free(bounds);
    PyErr_SetString(PyExc_ValueError,
                    "total_tokens must be >= cu_seqlens[-1] and divisible by chunk_size");
    return NULL;
  }
  int64_t n64 = total_tokens / chunk_size;
  if (n64 < 1 || n64 > INT_MAX - 64) {
    free(bounds);
    PyErr_SetString(PyExc_ValueError,
                    "chunk count must be a positive int32");
    return NULL;
  }
  int n = (int)n64;
  int num_docs = (int)(nb - 1);

  /* Buffers allocated for GIL-free preparation and solve. */
  int64_t *work_i64 = malloc((size_t)n * sizeof(int64_t));
  double *work_f64 = malloc((size_t)n * sizeof(double));
  int32_t *parts = malloc((size_t)n * sizeof(int32_t));
  int32_t *part_offsets = malloc(((size_t)ranks + 1) * sizeof(int32_t));
  double timings[7] = {0};
  char error[1024] = {0};
  int status = 0;

  if (!work_i64 || !work_f64 || !parts || !part_offsets) {
    free(bounds);
    free(work_i64);
    free(work_f64);
    free(parts);
    free(part_offsets);
    return PyErr_NoMemory();
  }

  Py_BEGIN_ALLOW_THREADS
  /* Pass 1: compute per-chunk causal areas, direct packed-causal piece intervals
   * (skipping bitset materialization & rescan), and affinity group counts. */
  size_t pcap = (size_t)n + (size_t)num_docs + 16;
  int32_t *powners = malloc(pcap * sizeof(int32_t));
  int32_t *pfirst = malloc(pcap * sizeof(int32_t));
  int32_t *pcount = malloc(pcap * sizeof(int32_t));
  int64_t *plengths = malloc(pcap * sizeof(int64_t));

  /* Group table: 0..num_docs-1 are ("sample", d); grows only if padding chunks exist. */
  int gcap = num_docs + 16;
  FastGroup *groups = calloc((size_t)gcap, sizeof(FastGroup));
  int *doc_to_gid = malloc((size_t)num_docs * sizeof(int));
  int *job_primary_gid = malloc((size_t)n * sizeof(int));
  size_t gpair_cap = (size_t)n + (size_t)num_docs + 16;
  int32_t *gpair_gid = malloc(gpair_cap * sizeof(int32_t));
  int32_t *gpair_job = malloc(gpair_cap * sizeof(int32_t));

  if (!powners || !pfirst || !pcount || !plengths || !groups ||
      !doc_to_gid || !job_primary_gid || !gpair_gid || !gpair_job) {
    snprintf(error, sizeof(error), "native causal preparation allocation failed");
    status = 2;
  } else {
    for (int d = 0; d < num_docs; d++)
      doc_to_gid[d] = -1;
    int ng = 0, np_direct = 0;
    size_t npairs = 0;
    int doc = 0;
    for (int j = 0; j < n; j++) {
      int64_t s = (int64_t)j * chunk_size;
      int64_t e = s + chunk_size;
      int64_t area = 0;
      int primary_gid = -1;
      int64_t cur = s;
      int chunk_first_piece = np_direct;
      int prev_last_chunk = -1;
      while (cur < e && cur < valid_end) {
        while (doc < num_docs && bounds[doc + 1] <= cur)
          doc++;
        if (doc >= num_docs)
          break;
        int64_t a = bounds[doc], b = bounds[doc + 1];
        int64_t stop = e < b ? e : b;
        int64_t lo = cur - a, hi = stop - a;
        int64_t count = hi - lo;
        area += count * (lo + 1 + hi) / 2;

        int gid = doc_to_gid[doc];
        if (gid < 0) {
          if (ng >= gcap) {
            int next_gcap = gcap * 2;
            groups = realloc(groups, (size_t)next_gcap * sizeof(FastGroup));
            memset(groups + gcap, 0, (size_t)(next_gcap - gcap) * sizeof(FastGroup));
            gcap = next_gcap;
          }
          gid = ng++;
          doc_to_gid[doc] = gid;
          groups[gid].kind = 1;
          groups[gid].label = doc;
        }
        if (primary_gid < 0)
          primary_gid = gid;
        if (npairs >= gpair_cap) {
          gpair_cap *= 2;
          gpair_gid = realloc(gpair_gid, gpair_cap * sizeof(int32_t));
          gpair_job = realloc(gpair_job, gpair_cap * sizeof(int32_t));
        }
        gpair_gid[npairs] = gid;
        gpair_job[npairs] = j;
        npairs++;
        groups[gid].count++;

        /* Direct causal dependency: tokens [cur, stop) in doc are owned by j
         * and consumed by contiguous chunks [j, last_chunk]. */
        int last_chunk = (int)((b - 1) / chunk_size);
        if (np_direct > chunk_first_piece && last_chunk == prev_last_chunk) {
          plengths[np_direct - 1] += count;
        } else {
          if ((size_t)np_direct + 1 >= pcap) {
            pcap *= 2;
            powners = realloc(powners, pcap * sizeof(int32_t));
            pfirst = realloc(pfirst, pcap * sizeof(int32_t));
            pcount = realloc(pcount, pcap * sizeof(int32_t));
            plengths = realloc(plengths, pcap * sizeof(int64_t));
          }
          powners[np_direct] = j;
          pfirst[np_direct] = j;
          pcount[np_direct] = last_chunk - j + 1;
          plengths[np_direct] = count;
          np_direct++;
          prev_last_chunk = last_chunk;
        }
        cur = stop;
      }
      work_i64[j] = area;
      work_f64[j] = (double)area;
      if (primary_gid < 0) {
        /* Padding / empty chunk -> ("job", j) group */
        if (ng >= gcap) {
          int next_gcap = gcap * 2;
          groups = realloc(groups, (size_t)next_gcap * sizeof(FastGroup));
          memset(groups + gcap, 0, (size_t)(next_gcap - gcap) * sizeof(FastGroup));
          gcap = next_gcap;
        }
        int gid = ng++;
        groups[gid].kind = 0;
        groups[gid].label = j;
        groups[gid].count = 1;
        primary_gid = gid;
        if (npairs >= gpair_cap) {
          gpair_cap *= 2;
          gpair_gid = realloc(gpair_gid, gpair_cap * sizeof(int32_t));
          gpair_job = realloc(gpair_job, gpair_cap * sizeof(int32_t));
        }
        gpair_gid[npairs] = gid;
        gpair_job[npairs] = j;
        npairs++;
      }
      job_primary_gid[j] = primary_gid;
      groups[primary_gid].supply_count++;
      groups[primary_gid].supply_weight += (double)area;
    }

    /* Accumulate placement weights and build CSR arrays for groups. */
    for (size_t k = 0; k < npairs; k++)
      groups[gpair_gid[k]].weight += work_f64[gpair_job[k]];

    int total_gjobs = 0, total_sjobs = 0;
    for (int g = 0; g < ng; g++) {
      groups[g].start = total_gjobs;
      total_gjobs += groups[g].count;
      groups[g].count = 0;
      groups[g].supply_start = total_sjobs;
      total_sjobs += groups[g].supply_count;
      groups[g].supply_count = 0;
    }
    int32_t *gjobs_raw = malloc((size_t)total_gjobs * sizeof(int32_t));
    int32_t *sjobs_raw = malloc((size_t)total_sjobs * sizeof(int32_t));
    FastGroup **place_ptrs = malloc((size_t)ng * sizeof(FastGroup *));
    FastGroup **supply_ptrs = malloc((size_t)ng * sizeof(FastGroup *));
    int64_t *goff = malloc(((size_t)ng + 1) * sizeof(int64_t));
    int32_t *groupjobs = malloc((size_t)total_gjobs * sizeof(int32_t));
    int32_t *supplyorder = malloc((size_t)n * sizeof(int32_t));
    Pair *spairs = malloc((size_t)n * sizeof(Pair));

    if (!gjobs_raw || !sjobs_raw || !place_ptrs || !supply_ptrs || !goff ||
        !groupjobs || !supplyorder || !spairs) {
      snprintf(error, sizeof(error), "native causal group allocation failed");
      status = 2;
    } else {
      for (size_t k = 0; k < npairs; k++) {
        int g = gpair_gid[k];
        gjobs_raw[groups[g].start + groups[g].count++] = gpair_job[k];
      }
      for (int j = 0; j < n; j++) {
        int g = job_primary_gid[j];
        sjobs_raw[groups[g].supply_start + groups[g].supply_count++] = j;
      }
      int ns = 0;
      for (int g = 0; g < ng; g++) {
        place_ptrs[g] = &groups[g];
        if (groups[g].supply_count > 0)
          supply_ptrs[ns++] = &groups[g];
      }
      qsort(place_ptrs, (size_t)ng, sizeof(FastGroup *), fast_group_cmp_place);
      qsort(supply_ptrs, (size_t)ns, sizeof(FastGroup *), fast_group_cmp_supply);

      int64_t at = 0;
      for (int i = 0; i < ng; i++) {
        FastGroup *g = place_ptrs[i];
        goff[i] = at;
        memcpy(groupjobs + at, gjobs_raw + g->start,
               (size_t)g->count * sizeof(int32_t));
        at += g->count;
      }
      goff[ng] = at;

      int out_pos = 0;
      for (int i = 0; i < ns; i++) {
        FastGroup *g = supply_ptrs[i];
        for (int k = 0; k < g->supply_count; k++) {
          int job = sjobs_raw[g->supply_start + k];
          spairs[k] = (Pair){work_f64[job], job};
        }
        pair_sort(spairs, g->supply_count);
        for (int k = 0; k < g->supply_count; k++)
          supplyorder[out_pos++] = spairs[k].id;
      }

      status = solve_impl(n, ranks, domain, work_f64, np_direct, powners,
                          plengths, NULL, NULL, ng, goff, groupjobs,
                          supplyorder, rounds, threshold, intra, cross, parts,
                          part_offsets, timings, error, (int)sizeof(error),
                          NULL, pfirst, pcount);
    }
    free(gjobs_raw);
    free(sjobs_raw);
    free(place_ptrs);
    free(supply_ptrs);
    free(goff);
    free(groupjobs);
    free(supplyorder);
    free(spairs);
  }
  free(powners);
  free(pfirst);
  free(pcount);
  free(plengths);
  free(groups);
  free(doc_to_gid);
  free(job_primary_gid);
  free(gpair_gid);
  free(gpair_job);
  Py_END_ALLOW_THREADS

  free(bounds);
  free(work_f64);

  if (status) {
    free(work_i64);
    free(parts);
    free(part_offsets);
    PyErr_SetString(status == 2 ? PyExc_MemoryError
                                : (strstr(error, "traffic exceeds int64")
                                       ? PyExc_ValueError
                                       : PyExc_RuntimeError),
                    error[0] ? error : "native causal solve failed");
    return NULL;
  }

  PyObject *py_parts = PyList_New(ranks);
  PyObject *py_loads = PyList_New(ranks);
  if (!py_parts || !py_loads) {
    Py_XDECREF(py_parts);
    Py_XDECREF(py_loads);
    free(work_i64);
    free(parts);
    free(part_offsets);
    return NULL;
  }
  int64_t minimax = 0;
  for (int r = 0; r < ranks; r++) {
    int off = part_offsets[r], cap = part_offsets[r + 1] - off;
    PyObject *bucket = PyList_New(cap);
    if (!bucket) {
      Py_DECREF(py_parts);
      Py_DECREF(py_loads);
      free(work_i64);
      free(parts);
      free(part_offsets);
      return NULL;
    }
    int64_t load = 0;
    for (int i = 0; i < cap; i++) {
      int j = parts[off + i];
      load += work_i64[j];
      PyObject *jid = PyLong_FromLong(j);
      if (!jid) {
        Py_DECREF(bucket);
        Py_DECREF(py_parts);
        Py_DECREF(py_loads);
        free(work_i64);
        free(parts);
        free(part_offsets);
        return NULL;
      }
      PyList_SET_ITEM(bucket, i, jid);
    }
    if (load > minimax)
      minimax = load;
    PyList_SET_ITEM(py_parts, r, bucket);
    PyObject *pload = PyLong_FromLongLong(load);
    if (!pload) {
      Py_DECREF(py_parts);
      Py_DECREF(py_loads);
      free(work_i64);
      free(parts);
      free(part_offsets);
      return NULL;
    }
    PyList_SET_ITEM(py_loads, r, pload);
  }
  free(work_i64);
  free(parts);
  free(part_offsets);
  PyObject *py_minimax = PyLong_FromLongLong(minimax);
  if (!py_minimax) {
    Py_DECREF(py_parts);
    Py_DECREF(py_loads);
    return NULL;
  }
  PyObject *ret = PyTuple_Pack(3, py_minimax, py_parts, py_loads);
  Py_DECREF(py_minimax);
  Py_DECREF(py_parts);
  Py_DECREF(py_loads);
  return ret;
}

/* OPT-S5: Direct C11 entry point for general self-attention from (q_ranges, k_ranges, attn_mask_types).
 * mask_type: 0 = FULL, 1 = CAUSAL (bottom-right aligned: q in [qs, qe) attends to k in [ks, min(ke, ks + (q-qs) + 1))
 *            when q/k lengths match, or standard causal k <= q if qs==ks && qe==ke).
 * Accepts sequences of (start, end) pairs for q_ranges and k_ranges, optional mask_types
 * (default all CAUSAL=1), chunk_size, ranks, domain, rounds, threshold, intra, cross, total_tokens.
 * Releases the GIL for chunking, exact area calculation, affinity grouping, dependency sweep and solve. */
static PyObject *solve_self_attn_from_qk_ranges_py(PyObject *self,
                                                   PyObject *args) {
  (void)self;
  PyObject *q_arg, *k_arg, *mask_arg = Py_None;
  int chunk_size, ranks, domain, rounds;
  int64_t total_tokens_arg = -1;
  double threshold, intra, cross;
  if (!PyArg_ParseTuple(args, "OOiiiiddd|OL", &q_arg, &k_arg, &chunk_size,
                        &ranks, &domain, &rounds, &threshold, &intra, &cross,
                        &mask_arg, &total_tokens_arg))
    return NULL;

  PyObject *q_seq = PySequence_Fast(q_arg, "q_ranges must be a sequence");
  if (!q_seq)
    return NULL;
  PyObject *k_seq = PySequence_Fast(k_arg, "k_ranges must be a sequence");
  if (!k_seq) {
    Py_DECREF(q_seq);
    return NULL;
  }
  Py_ssize_t m = PySequence_Fast_GET_SIZE(q_seq);
  if (m < 1 || PySequence_Fast_GET_SIZE(k_seq) != m) {
    Py_DECREF(q_seq);
    Py_DECREF(k_seq);
    PyErr_SetString(PyExc_ValueError,
                    "q_ranges and k_ranges must be non-empty sequences of equal length");
    return NULL;
  }
  if (chunk_size < 1 || ranks < 1 || domain < 1 || ranks % domain ||
      rounds < 0 || !isfinite(threshold) || threshold < 1.0 ||
      !isfinite(intra) || intra <= 0 || !isfinite(cross) || cross <= 0) {
    Py_DECREF(q_seq);
    Py_DECREF(k_seq);
    PyErr_SetString(PyExc_ValueError, "invalid self-attention dispatch parameters");
    return NULL;
  }

  PyObject *m_seq = NULL;
  if (mask_arg != Py_None) {
    m_seq = PySequence_Fast(mask_arg, "mask_types must be a sequence or None");
    if (!m_seq) {
      Py_DECREF(q_seq);
      Py_DECREF(k_seq);
      return NULL;
    }
    if (PySequence_Fast_GET_SIZE(m_seq) != m) {
      Py_DECREF(q_seq);
      Py_DECREF(k_seq);
      Py_DECREF(m_seq);
      PyErr_SetString(PyExc_ValueError,
                      "mask_types must have the same length as q_ranges");
      return NULL;
    }
  }

  int64_t *qs = malloc((size_t)m * sizeof(int64_t));
  int64_t *qe = malloc((size_t)m * sizeof(int64_t));
  int64_t *ks = malloc((size_t)m * sizeof(int64_t));
  int64_t *ke = malloc((size_t)m * sizeof(int64_t));
  int *mtypes = malloc((size_t)m * sizeof(int));
  if (!qs || !qe || !ks || !ke || !mtypes) {
    free(qs);
    free(qe);
    free(ks);
    free(ke);
    free(mtypes);
    Py_DECREF(q_seq);
    Py_DECREF(k_seq);
    Py_XDECREF(m_seq);
    return PyErr_NoMemory();
  }

  int64_t max_coord = 0;
  for (Py_ssize_t i = 0; i < m; i++) {
    PyObject *qi = PySequence_Fast_GET_ITEM(q_seq, i);
    PyObject *ki = PySequence_Fast_GET_ITEM(k_seq, i);
    PyObject *qt = PySequence_Fast(qi, "q_range item must be a 2-element sequence");
    if (!qt || PySequence_Fast_GET_SIZE(qt) != 2) {
      Py_XDECREF(qt);
      if (!PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "each q_range must have 2 elements (start, end)");
      goto parse_err;
    }
    PyObject *kt = PySequence_Fast(ki, "k_range item must be a 2-element sequence");
    if (!kt || PySequence_Fast_GET_SIZE(kt) != 2) {
      Py_DECREF(qt);
      Py_XDECREF(kt);
      if (!PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "each k_range must have 2 elements (start, end)");
      goto parse_err;
    }
    int ov0 = 0, ov1 = 0, ov2 = 0, ov3 = 0;
    int64_t a = PyLong_AsLongLongAndOverflow(PySequence_Fast_GET_ITEM(qt, 0), &ov0);
    int64_t b = PyLong_AsLongLongAndOverflow(PySequence_Fast_GET_ITEM(qt, 1), &ov1);
    int64_t c0 = PyLong_AsLongLongAndOverflow(PySequence_Fast_GET_ITEM(kt, 0), &ov2);
    int64_t d0 = PyLong_AsLongLongAndOverflow(PySequence_Fast_GET_ITEM(kt, 1), &ov3);
    Py_DECREF(qt);
    Py_DECREF(kt);
    if (ov0 || ov1 || ov2 || ov3 || PyErr_Occurred() || a < 0 || b < a || c0 < 0 || d0 < c0) {
      if (!PyErr_Occurred() || PyErr_ExceptionMatches(PyExc_OverflowError))
        PyErr_SetString(PyExc_ValueError, "q/k range coordinates must be valid non-negative int64 [start, end)");
      goto parse_err;
    }
    qs[i] = a;
    qe[i] = b;
    ks[i] = c0;
    ke[i] = d0;
    if (b > max_coord)
      max_coord = b;
    if (d0 > max_coord)
      max_coord = d0;
    if (m_seq) {
      long mt = PyLong_AsLong(PySequence_Fast_GET_ITEM(m_seq, i));
      if (PyErr_Occurred() || (mt != 0 && mt != 1)) {
        if (!PyErr_Occurred())
          PyErr_SetString(PyExc_ValueError, "mask_types entries must be 0 (full) or 1 (causal)");
        goto parse_err;
      }
      mtypes[i] = (int)mt;
    } else {
      mtypes[i] = 1;
    }
  }
  Py_DECREF(q_seq);
  Py_DECREF(k_seq);
  Py_XDECREF(m_seq);

  int64_t total_tokens = total_tokens_arg >= 0 ? total_tokens_arg : max_coord;
  if (total_tokens < max_coord || total_tokens == 0 ||
      total_tokens % chunk_size != 0) {
    free(qs);
    free(qe);
    free(ks);
    free(ke);
    free(mtypes);
    PyErr_SetString(PyExc_ValueError,
                    "total_tokens must be >= max(q/k end) and divisible by chunk_size");
    return NULL;
  }
  int64_t n64 = total_tokens / chunk_size;
  if (n64 < 1 || n64 > INT_MAX - 64) {
    free(qs);
    free(qe);
    free(ks);
    free(ke);
    free(mtypes);
    PyErr_SetString(PyExc_ValueError, "chunk count must be a positive int32");
    return NULL;
  }
  int n = (int)n64;
  int num_slices = (int)m;

  int64_t *work_i64 = calloc((size_t)n, sizeof(int64_t));
  double *work_f64 = calloc((size_t)n, sizeof(double));
  int32_t *parts = calloc((size_t)n, sizeof(int32_t));
  int32_t *part_offsets = calloc((size_t)ranks + 1, sizeof(int32_t));
  double timings[7] = {0};
  char error[1024] = {0};
  int status = 0;

  if (!work_i64 || !work_f64 || !parts || !part_offsets) {
    free(qs);
    free(qe);
    free(ks);
    free(ke);
    free(mtypes);
    free(work_i64);
    free(work_f64);
    free(parts);
    free(part_offsets);
    return PyErr_NoMemory();
  }

  Py_BEGIN_ALLOW_THREADS
  size_t rcap = (size_t)n * 2 + (size_t)num_slices * 2 + 16;
  int64_t *rstarts = malloc(rcap * sizeof(int64_t));
  int64_t *rends = malloc(rcap * sizeof(int64_t));
  int32_t *rids = malloc(rcap * sizeof(int32_t));
  int32_t *rowned = malloc(rcap * sizeof(int32_t));

  int max_groups = num_slices + n;
  FastGroup *groups = calloc((size_t)max_groups, sizeof(FastGroup));
  int *slice_to_gid = malloc((size_t)num_slices * sizeof(int));
  int *job_primary_gid = malloc((size_t)n * sizeof(int));
  size_t gpair_cap = (size_t)n + (size_t)num_slices * 2 + 16;
  int32_t *gpair_gid = malloc(gpair_cap * sizeof(int32_t));
  int32_t *gpair_job = malloc(gpair_cap * sizeof(int32_t));

  if (!rstarts || !rends || !rids || !rowned || !groups || !slice_to_gid ||
      !job_primary_gid || !gpair_gid || !gpair_job) {
    snprintf(error, sizeof(error), "native qk preparation allocation failed");
    status = 2;
  } else {
    for (int s = 0; s < num_slices; s++)
      slice_to_gid[s] = -1;
    for (int j = 0; j < n; j++)
      job_primary_gid[j] = -1;

    int ng = 0, nr = 0;
    size_t npairs = 0;
    /* Emit ownership intervals [j*chunk, (j+1)*chunk) */
    for (int j = 0; j < n; j++) {
      rstarts[nr] = (int64_t)j * chunk_size;
      rends[nr] = (int64_t)(j + 1) * chunk_size;
      rids[nr] = j;
      rowned[nr] = 1;
      nr++;
    }

    /* Process each (q_range, k_range, mask_type) slice */
    for (int sl = 0; sl < num_slices; sl++) {
      int64_t q0 = qs[sl], q1 = qe[sl], k0 = ks[sl], k1 = ke[sl];
      if (q0 >= q1 || k0 >= k1)
        continue;
      int mt = mtypes[sl];
      int64_t klen = k1 - k0;
      int j_start = (int)(q0 / chunk_size);
      int j_end = (int)((q1 - 1) / chunk_size);
      for (int j = j_start; j <= j_end; j++) {
        int64_t cs = (int64_t)j * chunk_size, ce = cs + chunk_size;
        int64_t lo = q0 > cs ? q0 : cs;
        int64_t hi = q1 < ce ? q1 : ce;
        if (lo >= hi)
          continue;
        int64_t cnt = hi - lo;
        int64_t area = 0;
        int64_t req_s = k0, req_e = k1;
        if (mt == 0) {
          /* Full attention: every q in [lo, hi) attends to all of [k0, k1). */
          area = cnt * klen;
          req_s = k0;
          req_e = k1;
        } else {
          /* Causal attention (bottom-right aligned, matching MagiAttention):
           * for q at offset d = q - q0 in [0, qlen), visible key count is
           * v(d) = clamp(d + 1 + (klen - qlen), 0, klen), attending to
           * [k0, k0 + v(d)). */
          int64_t qlen = q1 - q0;
          int64_t shift = klen - qlen;
          int64_t u0 = (lo - q0) + 1 + shift;
          int64_t u1 = (hi - q0) + shift;
          if (u1 <= 0) {
            area = 0;
            req_e = req_s;
          } else {
            int64_t max_vis = u1 < klen ? u1 : klen;
            req_e = k0 + max_vis;
            int64_t a = u0 > 1 ? u0 : 1;
            int64_t b = u1 < klen ? u1 : klen;
            if (a <= b) {
              area += (b - a + 1) * (a + b) / 2;
            }
            if (u1 > klen) {
              int64_t sat_lo = (u0 - 1) > klen ? (u0 - 1) : klen;
              area += (u1 - sat_lo) * klen;
            }
          }
        }
        work_i64[j] += area;

        if (req_s < req_e) {
          if ((size_t)nr + 1 >= rcap) {
            rcap *= 2;
            rstarts = realloc(rstarts, rcap * sizeof(int64_t));
            rends = realloc(rends, rcap * sizeof(int64_t));
            rids = realloc(rids, rcap * sizeof(int32_t));
            rowned = realloc(rowned, rcap * sizeof(int32_t));
          }
          rstarts[nr] = req_s;
          rends[nr] = req_e;
          rids[nr] = j;
          rowned[nr] = 0;
          nr++;
        }

        int gid = slice_to_gid[sl];
        if (gid < 0) {
          gid = ng++;
          slice_to_gid[sl] = gid;
          groups[gid].kind = 1;
          groups[gid].label = sl;
        }
        if (job_primary_gid[j] < 0)
          job_primary_gid[j] = gid;
        if (npairs >= gpair_cap) {
          gpair_cap *= 2;
          gpair_gid = realloc(gpair_gid, gpair_cap * sizeof(int32_t));
          gpair_job = realloc(gpair_job, gpair_cap * sizeof(int32_t));
        }
        gpair_gid[npairs] = gid;
        gpair_job[npairs] = j;
        npairs++;
        groups[gid].count++;
      }
    }

    for (int j = 0; j < n; j++) {
      work_f64[j] = (double)work_i64[j];
      if (job_primary_gid[j] < 0) {
        int gid = ng++;
        groups[gid].kind = 0;
        groups[gid].label = j;
        groups[gid].count = 1;
        job_primary_gid[j] = gid;
        if (npairs >= gpair_cap) {
          gpair_cap *= 2;
          gpair_gid = realloc(gpair_gid, gpair_cap * sizeof(int32_t));
          gpair_job = realloc(gpair_job, gpair_cap * sizeof(int32_t));
        }
        gpair_gid[npairs] = gid;
        gpair_job[npairs] = j;
        npairs++;
      }
      int pg = job_primary_gid[j];
      groups[pg].supply_count++;
      groups[pg].supply_weight += work_f64[j];
    }

    for (size_t k = 0; k < npairs; k++)
      groups[gpair_gid[k]].weight += work_f64[gpair_job[k]];

    int total_gjobs = 0, total_sjobs = 0;
    for (int g = 0; g < ng; g++) {
      groups[g].start = total_gjobs;
      total_gjobs += groups[g].count;
      groups[g].count = 0;
      groups[g].supply_start = total_sjobs;
      total_sjobs += groups[g].supply_count;
      groups[g].supply_count = 0;
    }
    int32_t *gjobs_raw = malloc((size_t)total_gjobs * sizeof(int32_t));
    int32_t *sjobs_raw = malloc((size_t)total_sjobs * sizeof(int32_t));
    FastGroup **place_ptrs = malloc((size_t)ng * sizeof(FastGroup *));
    FastGroup **supply_ptrs = malloc((size_t)ng * sizeof(FastGroup *));
    int64_t *goff = malloc(((size_t)ng + 1) * sizeof(int64_t));
    int32_t *groupjobs = malloc((size_t)total_gjobs * sizeof(int32_t));
    int32_t *supplyorder = malloc((size_t)n * sizeof(int32_t));
    Pair *spairs = malloc((size_t)n * sizeof(Pair));

    if (!gjobs_raw || !sjobs_raw || !place_ptrs || !supply_ptrs || !goff ||
        !groupjobs || !supplyorder || !spairs) {
      snprintf(error, sizeof(error), "native qk group allocation failed");
      status = 2;
    } else {
      for (size_t k = 0; k < npairs; k++) {
        int g = gpair_gid[k];
        gjobs_raw[groups[g].start + groups[g].count++] = gpair_job[k];
      }
      for (int j = 0; j < n; j++) {
        int g = job_primary_gid[j];
        sjobs_raw[groups[g].supply_start + groups[g].supply_count++] = j;
      }
      int ns = 0;
      for (int g = 0; g < ng; g++) {
        place_ptrs[g] = &groups[g];
        if (groups[g].supply_count > 0)
          supply_ptrs[ns++] = &groups[g];
      }
      qsort(place_ptrs, (size_t)ng, sizeof(FastGroup *), fast_group_cmp_place);
      qsort(supply_ptrs, (size_t)ns, sizeof(FastGroup *), fast_group_cmp_supply);

      int64_t at = 0;
      for (int i = 0; i < ng; i++) {
        FastGroup *g = place_ptrs[i];
        goff[i] = at;
        memcpy(groupjobs + at, gjobs_raw + g->start,
               (size_t)g->count * sizeof(int32_t));
        at += g->count;
      }
      goff[ng] = at;

      int out_pos = 0;
      for (int i = 0; i < ns; i++) {
        FastGroup *g = supply_ptrs[i];
        for (int k = 0; k < g->supply_count; k++) {
          int job = sjobs_raw[g->supply_start + k];
          spairs[k] = (Pair){work_f64[job], job};
        }
        pair_sort(spairs, g->supply_count);
        for (int k = 0; k < g->supply_count; k++)
          supplyorder[out_pos++] = spairs[k].id;
      }

      DependencySweep *sweep = ma_dependency_sweep(
          n, nr, rstarts, rends, rids, rowned, error, (int)sizeof(error));
      if (!sweep) {
        status = 1;
      } else {
        status = solve_impl(n, ranks, domain, work_f64, sweep->count,
                            sweep->owners, sweep->lengths, sweep->offsets,
                            sweep->bits, ng, goff, groupjobs, supplyorder,
                            rounds, threshold, intra, cross, parts,
                            part_offsets, timings, error, (int)sizeof(error),
                            sweep->shifts, NULL, NULL);
        ma_dependency_free(sweep);
      }
    }
    free(gjobs_raw);
    free(sjobs_raw);
    free(place_ptrs);
    free(supply_ptrs);
    free(goff);
    free(groupjobs);
    free(supplyorder);
    free(spairs);
  }
  free(rstarts);
  free(rends);
  free(rids);
  free(rowned);
  free(groups);
  free(slice_to_gid);
  free(job_primary_gid);
  free(gpair_gid);
  free(gpair_job);
  Py_END_ALLOW_THREADS

  free(qs);
  free(qe);
  free(ks);
  free(ke);
  free(mtypes);
  free(work_f64);

  if (status) {
    free(work_i64);
    free(parts);
    free(part_offsets);
    PyErr_SetString(status == 2 ? PyExc_MemoryError
                                : (strstr(error, "traffic exceeds int64")
                                       ? PyExc_ValueError
                                       : PyExc_RuntimeError),
                    error[0] ? error : "native qk solve failed");
    return NULL;
  }

  PyObject *py_parts = PyList_New(ranks);
  PyObject *py_loads = PyList_New(ranks);
  if (!py_parts || !py_loads) {
    Py_XDECREF(py_parts);
    Py_XDECREF(py_loads);
    free(work_i64);
    free(parts);
    free(part_offsets);
    return NULL;
  }
  int64_t minimax = 0;
  for (int r = 0; r < ranks; r++) {
    int off = part_offsets[r], cap = part_offsets[r + 1] - off;
    PyObject *bucket = PyList_New(cap);
    if (!bucket) {
      Py_DECREF(py_parts);
      Py_DECREF(py_loads);
      free(work_i64);
      free(parts);
      free(part_offsets);
      return NULL;
    }
    int64_t load = 0;
    for (int i = 0; i < cap; i++) {
      int j = parts[off + i];
      load += work_i64[j];
      PyObject *jid = PyLong_FromLong(j);
      if (!jid) {
        Py_DECREF(bucket);
        Py_DECREF(py_parts);
        Py_DECREF(py_loads);
        free(work_i64);
        free(parts);
        free(part_offsets);
        return NULL;
      }
      PyList_SET_ITEM(bucket, i, jid);
    }
    if (load > minimax)
      minimax = load;
    PyList_SET_ITEM(py_parts, r, bucket);
    PyObject *pload = PyLong_FromLongLong(load);
    if (!pload) {
      Py_DECREF(py_parts);
      Py_DECREF(py_loads);
      free(work_i64);
      free(parts);
      free(part_offsets);
      return NULL;
    }
    PyList_SET_ITEM(py_loads, r, pload);
  }
  free(work_i64);
  free(parts);
  free(part_offsets);
  PyObject *py_minimax = PyLong_FromLongLong(minimax);
  if (!py_minimax) {
    Py_DECREF(py_parts);
    Py_DECREF(py_loads);
    return NULL;
  }
  PyObject *ret = PyTuple_Pack(3, py_minimax, py_parts, py_loads);
  Py_DECREF(py_minimax);
  Py_DECREF(py_parts);
  Py_DECREF(py_loads);
  return ret;

parse_err:
  free(qs);
  free(qe);
  free(ks);
  free(ke);
  free(mtypes);
  Py_DECREF(q_seq);
  Py_DECREF(k_seq);
  Py_XDECREF(m_seq);
  return NULL;
}

static PyMethodDef methods[] = {
    {"prepare_workloads", prepare_workloads_py, METH_O,
     "Validate builtin workloads and job indices, or return None."},
    {"prepare_dependencies", prepare_dependencies_py, METH_VARARGS,
     "Prepare native dependency intervals."},
    {"prepare_groups", prepare_groups_py, METH_VARARGS,
     "Prepare exact integer affinity groups, or return None for the generic "
     "path."},
    {"solve_causal_from_boundaries", solve_causal_from_boundaries_py,
     METH_VARARGS,
     "Prepare and solve packed-causal dispatch directly from cu_seqlens in C."},
    {"solve_self_attn_from_qk_ranges", solve_self_attn_from_qk_ranges_py,
     METH_VARARGS,
     "Prepare and solve general self-attention dispatch directly from (q_ranges, k_ranges) in C."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_hierarchical",
                                    NULL, -1, methods};
PyMODINIT_FUNC PyInit__hierarchical(void) { return PyModule_Create(&module); }
