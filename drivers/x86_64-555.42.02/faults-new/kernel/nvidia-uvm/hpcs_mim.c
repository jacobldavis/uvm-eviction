#include "uvm_common.h"
#include "uvm_gpu.h"
#include "uvm_va_space.h"
#include "nv-kthread-q.h"
#include "hpcs_mim.h"

static unsigned int hpcs_online_mim = 0;
static unsigned int hpcs_mim_window = 1000;
static unsigned int hpcs_mim_min_mb = 1024;
static unsigned int hpcs_mim_stable = 1;
// 1: pin what the knapsack picks ('d'); 0: leave it on 'm' (v2)
static unsigned int hpcs_mim_pin = 1;
// weight of the newest window in ppm; 0: plain mean over all windows
static unsigned int hpcs_mim_decay = 0;
// 1: start the averages over at each kernel begin marker (needs the marker library)
static unsigned int hpcs_mim_kernel_reset = 0;
// 1: print every closed window
static unsigned int hpcs_mim_verbose = 0;
// share of GPU memory the knapsack may pin, in ppm
static unsigned int hpcs_mim_capacity = 900000;
// 1: when the knapsack can't pin everything, what it leaves out goes to 'h' instead of the rule's label
static unsigned int hpcs_mim_unpinned_h = 0;
// CPU faults after the GPU's first that make an allocation 'h' (the CPU reads it back); 0: off
static unsigned int hpcs_mim_cpu_faults = 1;
// 1: move an allocation to the GPU when it is pinned, instead of letting it fault in
static unsigned int hpcs_mim_prefetch = 0;
// 1: 'h' also maps the allocation's CPU pages on the GPU right away (accessed by); 0: faults map them
static unsigned int hpcs_mim_h_map = 1;
// knapsack value: each window's touch ratio is capped at this many ppm before averaging; 0: no cap
static unsigned int hpcs_mim_tr_cap = 0;
// knapsack value bonus for allocations already pinned, in ppm; 0: none
static unsigned int hpcs_mim_hysteresis = 0;
// an unpinned allocation that has had this share of its size evicted (ppm) since its label last
// changed is thrashing: it stays pinned from then on, ahead of the knapsack; 0: off
static unsigned int hpcs_mim_thrash = 0;
// allocations reused more than this (dr, ppm) get 'm' instead of 'h'; 0: off
static unsigned int hpcs_mim_h_dr_max = 1500000;
// with hpcs_mim_prefetch, windows that close while a prefetch runs are dropped, not averaged
static unsigned int hpcs_mim_prefetch_quiet = 1;
module_param(hpcs_online_mim, uint, S_IRUGO);
module_param(hpcs_mim_window, uint, S_IRUGO);
module_param(hpcs_mim_min_mb, uint, S_IRUGO);
module_param(hpcs_mim_stable, uint, S_IRUGO);
module_param(hpcs_mim_pin, uint, S_IRUGO);
module_param(hpcs_mim_decay, uint, S_IRUGO);
module_param(hpcs_mim_kernel_reset, uint, S_IRUGO);
module_param(hpcs_mim_verbose, uint, S_IRUGO);
module_param(hpcs_mim_capacity, uint, S_IRUGO);
module_param(hpcs_mim_unpinned_h, uint, S_IRUGO);
module_param(hpcs_mim_cpu_faults, uint, S_IRUGO);
module_param(hpcs_mim_prefetch, uint, S_IRUGO);
module_param(hpcs_mim_h_map, uint, S_IRUGO);
module_param(hpcs_mim_tr_cap, uint, S_IRUGO);
module_param(hpcs_mim_hysteresis, uint, S_IRUGO);
module_param(hpcs_mim_thrash, uint, S_IRUGO);
module_param(hpcs_mim_h_dr_max, uint, S_IRUGO);
module_param(hpcs_mim_prefetch_quiet, uint, S_IRUGO);

#define MIM_MAX_ALLOCS 64
#define MIM_MAX_WINDOW 4096
#define MIM_SLOTS (2 * MIM_MAX_WINDOW)
// metrics are fixed point, parts per million
#define MIM_SCALE 1000000ull
// MIM's thresholds (parse_metrics_relative.py)
#define MIM_STREAM_TR_MAX 5000ull
#define MIM_STREAM_D_MIGRATE 130000ull
#define MIM_NONSTREAM_D_MIGRATE 20000ull
#define MIM_DR_MIGRATE MIM_SCALE
// MIM's knapsack works in 0.1% steps of GPU memory
#define MIM_DP_UNITS 1000

typedef struct
{
    // NULL when the slot is free
    uvm_va_space_t *va_space;
    NvU64 start;
    NvU64 length;
    uvm_processor_id_t gpu_id;

    // current window
    NvU32 faults;
    NvU64 instances;
    NvU64 unique;
    NvU64 min_addr;
    NvU64 max_addr;
    // page number + 1 per slot, 0 is empty
    NvU64 *pages;

    // averages over closed windows (plain mean, or weighted with hpcs_mim_decay)
    NvU64 windows;
    NvU64 d_avg;
    NvU64 dr_avg;
    NvU64 tr_avg;
    // knapsack value: average of the capped touch ratio
    NvU64 value_avg;

    // bytes evicted while not pinned, since the label last changed; forced once that passes hpcs_mim_thrash
    NvU64 evicted;
    bool forced;

    // CPU faults since the GPU first faulted here; cpu_read once past hpcs_mim_cpu_faults
    bool gpu_faulted;
    NvU64 first_fault_ns;
    NvU32 cpu_faults;
    bool cpu_read;

    // last m/h from MIM's rules, before the knapsack
    char rule;
    char label;
    char candidate;
    NvU32 candidate_windows;
    bool pending;
    // stop deciding after a failed apply
    bool failed;
    nv_kthread_q_item_t item;
} hpcs_mim_alloc_t;

static hpcs_mim_alloc_t mim_allocs[MIM_MAX_ALLOCS];
static DEFINE_SPINLOCK(mim_lock);
static nv_kthread_q_t mim_q;
static bool mim_ready = false;
// GPU memory in bytes and the GPU's id, from the faulting GPU (one GPU assumed)
static NvU64 mim_gpu_mem = 0;
static uvm_processor_id_t mim_gpu_id;
// prefetches running, and windows dropped while one ran (hpcs_mim_prefetch_quiet)
static NvU32 mim_prefetching = 0;
static NvU64 mim_dropped = 0;
// knapsack tables, used under mim_lock
static NvU64 dp_best[MIM_DP_UNITS + 1];
static bool dp_keep[MIM_MAX_ALLOCS][MIM_DP_UNITS + 1];

static NvU32 window_size(void)
{
    if (hpcs_mim_window == 0)
        return 1;
    return hpcs_mim_window > MIM_MAX_WINDOW ? MIM_MAX_WINDOW : hpcs_mim_window;
}

static void reset_window(hpcs_mim_alloc_t *a)
{
    a->faults = 0;
    a->instances = 0;
    a->unique = 0;
    a->min_addr = ~0ull;
    a->max_addr = 0;
    memset(a->pages, 0, 2 * window_size() * sizeof(a->pages[0]));
}

// returns true if the page wasn't seen in this window
static bool add_page(hpcs_mim_alloc_t *a, NvU64 page)
{
    NvU32 slots = 2 * window_size();
    NvU32 i = (NvU32)((page * 0x9E3779B97F4A7C15ull) >> 32) % slots;

    while (a->pages[i]) {
        if (a->pages[i] == page + 1)
            return false;
        i = (i + 1) % slots;
    }
    a->pages[i] = page + 1;
    return true;
}

// knapsack capacity in units of 0.1% of GPU memory
static NvU32 capacity_units(void)
{
    return (NvU32)(MIM_DP_UNITS * min((NvU64)hpcs_mim_capacity, MIM_SCALE) / MIM_SCALE);
}

// share of GPU memory in knapsack units, rounded up
static NvU64 alloc_weight(hpcs_mim_alloc_t *a)
{
    return (a->length * MIM_DP_UNITS + mim_gpu_mem - 1) / mim_gpu_mem;
}

// mim_lock held. Units taken by the va_space's forced (thrashing) allocations
static NvU64 forced_units(uvm_va_space_t *va_space)
{
    NvU64 units = 0;
    NvU32 j;

    for (j = 0; j < MIM_MAX_ALLOCS; j++) {
        if (mim_allocs[j].va_space == va_space && mim_allocs[j].forced && !mim_allocs[j].cpu_read)
            units += alloc_weight(&mim_allocs[j]);
    }
    return units;
}

// mim_lock held. Marks the allocations of va_space that MIM's knapsack would pin ('d'), valued by
// mean touch ratio like the offline value (windows capped at hpcs_mim_tr_cap), sized as a fraction
// of GPU memory. Forced allocations are always marked.
// Returns true if they don't all fit
static bool knapsack_pinned(uvm_va_space_t *va_space, bool *pinned)
{
    NvU32 capacity = capacity_units(), units;
    NvU32 items[MIM_MAX_ALLOCS], weight[MIM_MAX_ALLOCS];
    NvU64 value[MIM_MAX_ALLOCS];
    NvU64 total = 0, forced;
    NvU32 n = 0, j, c, k;

    if (mim_gpu_mem == 0) {
        memset(pinned, 0, MIM_MAX_ALLOCS * sizeof(pinned[0]));
        return false;
    }

    // forced allocations are pinned first, the knapsack fills what is left
    forced = forced_units(va_space);
    units = forced < capacity ? capacity - (NvU32)forced : 0;

    for (j = 0; j < MIM_MAX_ALLOCS; j++) {
        hpcs_mim_alloc_t *a = &mim_allocs[j];
        NvU64 w;

        pinned[j] = false;
        if (a->va_space != va_space || a->cpu_read)
            continue;
        w = alloc_weight(a);
        total += w;
        if (a->forced) {
            pinned[j] = true;
            continue;
        }
        if (w > units)
            continue;
        items[n] = j;
        weight[n] = (NvU32)w;
        value[n] = a->value_avg + 1;
        if (a->label == 'd')
            value[n] = value[n] * (MIM_SCALE + hpcs_mim_hysteresis) / MIM_SCALE;
        n++;
    }

    memset(dp_best, 0, sizeof(dp_best));
    for (k = 0; k < n; k++) {
        memset(dp_keep[k], 0, sizeof(dp_keep[k]));
        for (c = units; c >= weight[k] && c > 0; c--) {
            if (dp_best[c - weight[k]] + value[k] > dp_best[c]) {
                dp_best[c] = dp_best[c - weight[k]] + value[k];
                dp_keep[k][c] = true;
            }
        }
    }
    c = units;
    for (k = n; k-- > 0;) {
        if (dp_keep[k][c]) {
            pinned[items[k]] = true;
            c -= weight[k];
        }
    }
    return total > capacity;
}

// label for an allocation the knapsack didn't pick
static char unpinned_label(hpcs_mim_alloc_t *a, bool full)
{
    if (a->cpu_read || (hpcs_mim_unpinned_h && full))
        return 'h';
    return a->rule;
}

// mim_lock held
static void schedule_label(hpcs_mim_alloc_t *a, char label)
{
    a->candidate = label;
    a->candidate_windows = hpcs_mim_stable;
    a->pending = true;
    nv_kthread_q_schedule_q_item(&mim_q, &a->item);
}

static NvU64 update_avg(NvU64 avg, NvU64 value, NvU64 windows)
{
    if (windows == 1 || hpcs_mim_decay >= MIM_SCALE)
        return value;
    // running mean
    if (hpcs_mim_decay == 0)
        return avg + ((NvS64)value - (NvS64)avg) / (NvS64)windows;
    return (avg * (MIM_SCALE - hpcs_mim_decay) + value * hpcs_mim_decay) / MIM_SCALE;
}

// mim_lock held
static void close_window(hpcs_mim_alloc_t *a)
{
    NvU64 span = a->max_addr - a->min_addr;
    NvU64 d, dr, tr;
    bool streaming, full;
    char rule, label;
    static bool pinned[MIM_MAX_ALLOCS];
    NvU32 j;

    if (mim_prefetching) {
        mim_dropped++;
        reset_window(a);
        return;
    }

    d = a->unique * MIM_SCALE / (span / 4096 + 1);
    dr = (a->instances - a->unique) * MIM_SCALE / a->unique;
    tr = span * MIM_SCALE / a->length;

    a->windows++;
    a->d_avg = update_avg(a->d_avg, d, a->windows);
    a->dr_avg = update_avg(a->dr_avg, dr, a->windows);
    a->tr_avg = update_avg(a->tr_avg, tr, a->windows);
    a->value_avg = update_avg(a->value_avg, hpcs_mim_tr_cap ? min(tr, (NvU64)hpcs_mim_tr_cap) : tr, a->windows);

    // same rules as predict_strat_hardcode
    streaming = a->dr_avg >= MIM_DR_MIGRATE && a->dr_avg <= 1000 * MIM_SCALE && a->tr_avg <= MIM_STREAM_TR_MAX;
    if (streaming)
        rule = a->d_avg >= MIM_STREAM_D_MIGRATE ? 'm' : 'h';
    else
        rule = (a->d_avg > MIM_NONSTREAM_D_MIGRATE && a->dr_avg > MIM_DR_MIGRATE) ? 'm' : 'h';
    if (rule == 'h' && hpcs_mim_h_dr_max && a->dr_avg > hpcs_mim_h_dr_max)
        rule = 'm';

    // an allocation left unpinned that keeps getting evicted is pinned from now on, if it fits
    if (hpcs_mim_thrash && hpcs_mim_pin && !a->forced && !a->cpu_read && a->label != 'd' && mim_gpu_mem &&
        a->evicted * MIM_SCALE >= a->length * (NvU64)hpcs_mim_thrash &&
        forced_units(a->va_space) + alloc_weight(a) <= capacity_units()) {
        a->forced = true;
        printk(KERN_INFO "hpcs_mim: 0x%llx thrashing (%llu MB evicted while unpinned), pinned from now on\n",
               a->start, a->evicted >> 20);
    }

    // knapsack picks are pinned ('d'), or kept on 'm' without hpcs_mim_pin
    full = knapsack_pinned(a->va_space, pinned);
    a->rule = rule;
    label = unpinned_label(a, full);
    if (pinned[a - mim_allocs])
        label = hpcs_mim_pin ? 'd' : 'm';

    if (hpcs_mim_verbose)
        printk(KERN_INFO "hpcs_mim: 0x%llx window %llu d %llu dr %llu tr %llu avg d %llu dr %llu tr %llu %s rule %c knapsack %d -> %c\n",
               a->start, a->windows, d, dr, tr, a->d_avg, a->dr_avg, a->tr_avg, streaming ? "streaming" : "non-streaming",
               rule, pinned[a - mim_allocs], label);

    if (label == a->candidate) {
        a->candidate_windows++;
    }
    else {
        a->candidate = label;
        a->candidate_windows = 1;
    }

    if (a->candidate != a->label && a->candidate_windows >= hpcs_mim_stable && !a->pending && !a->failed) {
        a->pending = true;
        nv_kthread_q_schedule_q_item(&mim_q, &a->item);
    }

    // allocations that joined or left the knapsack's set follow it now, not at their next window
    // (a pinned allocation may stop faulting once it is resident)
    for (j = 0; hpcs_mim_pin && j < MIM_MAX_ALLOCS; j++) {
        hpcs_mim_alloc_t *b = &mim_allocs[j];

        if (b == a || b->va_space != a->va_space || b->pending || b->failed || (b->label == 'd') == pinned[j])
            continue;
        schedule_label(b, pinned[j] ? 'd' : unpinned_label(b, full));
    }

    reset_window(a);
}

void hpcs_mim_record_batch(uvm_gpu_t *gpu, uvm_fault_service_batch_context_t *batch_context)
{
    NvU32 i, j;

    if (!hpcs_online_mim || !mim_ready)
        return;

    spin_lock(&mim_lock);
    for (i = 0; i < batch_context->num_coalesced_faults; i++) {
        uvm_fault_buffer_entry_t *entry = batch_context->ordered_fault_cache[i];
        NvU64 addr = entry->fault_address;
        hpcs_mim_alloc_t *a = NULL;

        for (j = 0; j < MIM_MAX_ALLOCS; j++) {
            if (mim_allocs[j].va_space == entry->va_space && entry->va_space &&
                addr >= mim_allocs[j].start && addr - mim_allocs[j].start < mim_allocs[j].length) {
                a = &mim_allocs[j];
                break;
            }
        }
        if (!a)
            continue;

        a->gpu_id = gpu->id;
        if (!a->gpu_faulted)
            a->first_fault_ns = NV_GETTIME();
        a->gpu_faulted = true;
        mim_gpu_mem = gpu->mem_info.size;
        mim_gpu_id = gpu->id;
        a->instances += entry->num_instances;
        if (add_page(a, addr / 4096))
            a->unique++;
        if (addr < a->min_addr)
            a->min_addr = addr;
        if (addr > a->max_addr)
            a->max_addr = addr;
        if (++a->faults >= window_size())
            close_window(a);
    }
    spin_unlock(&mim_lock);
}

static void apply_decision(void *args)
{
    hpcs_mim_alloc_t *a = args;
    uvm_va_space_t *va_space;
    uvm_processor_id_t gpu_id;
    NvU64 start, length, windows, d_avg, dr_avg, tr_avg, first_fault_ns, begin_ns, gpu_pages, dropped = 0;
    NV_STATUS status;
    char label;
    bool quiet;

    spin_lock(&mim_lock);
    if (!a->va_space || !a->pending) {
        spin_unlock(&mim_lock);
        return;
    }
    va_space = a->va_space;
    start = a->start;
    length = a->length;
    // relabelled before its first GPU fault: use the GPU the others fault on
    gpu_id = a->gpu_faulted ? a->gpu_id : mim_gpu_id;
    label = a->candidate;
    windows = a->windows;
    d_avg = a->d_avg;
    dr_avg = a->dr_avg;
    tr_avg = a->tr_avg;
    first_fault_ns = a->first_fault_ns;
    quiet = label == 'd' && hpcs_mim_prefetch && hpcs_mim_prefetch_quiet;
    if (quiet) {
        mim_prefetching++;
        dropped = mim_dropped;
    }
    spin_unlock(&mim_lock);

    // va_space stays valid: hpcs_mim_va_space_destroyed flushes this queue first
    begin_ns = NV_GETTIME();
    status = hpcs_mim_apply_policy(va_space, start, length, gpu_id, label, hpcs_mim_prefetch, hpcs_mim_h_map,
                                   &gpu_pages);

    spin_lock(&mim_lock);
    if (quiet) {
        mim_prefetching--;
        dropped = mim_dropped - dropped;
    }
    if (a->va_space == va_space && a->start == start) {
        if (status == NV_OK) {
            a->label = label;
            a->evicted = 0;
        }
        else {
            a->failed = true;
        }
        a->pending = false;
    }
    spin_unlock(&mim_lock);

    printk(KERN_INFO "hpcs_mim: 0x%llx (%llu MB) -> %c after %llu windows (d %llu dr %llu tr %llu ppm): %s "
           "(%llu ms after first GPU fault, %llu MB on GPU before, took %llu ms, %llu windows dropped)\n",
           start, length >> 20, label, windows, d_avg, dr_avg, tr_avg, nvstatusToString(status),
           first_fault_ns ? (begin_ns - first_fault_ns) / 1000000 : 0, gpu_pages * PAGE_SIZE >> 20,
           (NV_GETTIME() - begin_ns) / 1000000, dropped);
}

void hpcs_mim_range_created(uvm_va_space_t *va_space, NvU64 start, NvU64 length)
{
    hpcs_mim_alloc_t *free_slot = NULL;
    NvU32 i;

    if (!hpcs_online_mim || !mim_ready || length < ((NvU64)hpcs_mim_min_mb << 20))
        return;

    spin_lock(&mim_lock);
    for (i = 0; i < MIM_MAX_ALLOCS; i++) {
        hpcs_mim_alloc_t *a = &mim_allocs[i];

        // split pieces of an allocation already tracked
        if (a->va_space == va_space && start < a->start + a->length && a->start < start + length) {
            spin_unlock(&mim_lock);
            return;
        }
        if (!a->va_space && !free_slot)
            free_slot = a;
    }

    if (free_slot) {
        free_slot->va_space = va_space;
        free_slot->start = start;
        free_slot->length = length;
        free_slot->windows = 0;
        free_slot->d_avg = 0;
        free_slot->dr_avg = 0;
        free_slot->tr_avg = 0;
        free_slot->value_avg = 0;
        free_slot->evicted = 0;
        free_slot->forced = false;
        free_slot->gpu_faulted = false;
        free_slot->first_fault_ns = 0;
        free_slot->cpu_faults = 0;
        free_slot->cpu_read = false;
        free_slot->rule = 'm';
        free_slot->label = 'm';
        free_slot->candidate = 'm';
        free_slot->candidate_windows = 0;
        free_slot->pending = false;
        free_slot->failed = false;
        reset_window(free_slot);
    }
    spin_unlock(&mim_lock);

    if (free_slot)
        printk(KERN_INFO "hpcs_mim: tracking 0x%llx (%llu MB)\n", start, length >> 20);
    else
        printk(KERN_INFO "hpcs_mim: no free slot for 0x%llx (%llu MB)\n", start, length >> 20);
}

void hpcs_mim_range_destroyed(uvm_va_space_t *va_space, NvU64 start)
{
    NvU32 i;

    if (!mim_ready)
        return;

    spin_lock(&mim_lock);
    for (i = 0; i < MIM_MAX_ALLOCS; i++) {
        if (mim_allocs[i].va_space == va_space && mim_allocs[i].start == start) {
            mim_allocs[i].va_space = NULL;
            mim_allocs[i].pending = false;
        }
    }
    spin_unlock(&mim_lock);
}

void hpcs_mim_va_space_destroyed(uvm_va_space_t *va_space)
{
    NvU32 i;

    if (!mim_ready)
        return;

    spin_lock(&mim_lock);
    for (i = 0; i < MIM_MAX_ALLOCS; i++) {
        if (mim_allocs[i].va_space == va_space) {
            mim_allocs[i].va_space = NULL;
            mim_allocs[i].pending = false;
        }
    }
    spin_unlock(&mim_lock);

    // wait for a decision already applying to this va_space
    nv_kthread_q_flush(&mim_q);
}

void hpcs_mim_record_eviction(uvm_va_space_t *va_space, NvU64 addr, NvU64 bytes)
{
    NvU32 j;

    if (!hpcs_online_mim || !mim_ready || !hpcs_mim_thrash || !va_space)
        return;

    spin_lock(&mim_lock);
    for (j = 0; j < MIM_MAX_ALLOCS; j++) {
        hpcs_mim_alloc_t *a = &mim_allocs[j];

        if (a->va_space == va_space && addr >= a->start && addr - a->start < a->length) {
            if (a->label != 'd')
                a->evicted += bytes;
            break;
        }
    }
    spin_unlock(&mim_lock);
}

void hpcs_mim_record_cpu_fault(uvm_va_space_t *va_space, NvU64 addr)
{
    NvU32 j;

    if (!hpcs_online_mim || !mim_ready || !hpcs_mim_cpu_faults)
        return;

    spin_lock(&mim_lock);
    for (j = 0; j < MIM_MAX_ALLOCS; j++) {
        hpcs_mim_alloc_t *a = &mim_allocs[j];

        if (a->va_space != va_space || addr < a->start || addr - a->start >= a->length)
            continue;
        // the CPU filling it before the GPU starts doesn't count
        if (!a->gpu_faulted || a->cpu_read)
            break;
        if (++a->cpu_faults >= hpcs_mim_cpu_faults) {
            a->cpu_read = true;
            a->rule = 'h';
            printk(KERN_INFO "hpcs_mim: 0x%llx read by the CPU after %u faults\n", a->start, a->cpu_faults);
            if (a->label != 'h' && !a->pending && !a->failed)
                schedule_label(a, 'h');
        }
        break;
    }
    spin_unlock(&mim_lock);
}

void hpcs_mim_kernel_begin(void)
{
    NvU32 i;

    if (!hpcs_online_mim || !mim_ready || !hpcs_mim_kernel_reset)
        return;

    // the new kernel's windows start from scratch; the applied label stays until they disagree
    spin_lock(&mim_lock);
    for (i = 0; i < MIM_MAX_ALLOCS; i++) {
        hpcs_mim_alloc_t *a = &mim_allocs[i];

        if (!a->va_space)
            continue;
        a->windows = 0;
        a->candidate_windows = 0;
        if (a->faults)
            reset_window(a);
    }
    spin_unlock(&mim_lock);
}

int hpcs_mim_init(void)
{
    NvU32 i;

    if (!hpcs_online_mim)
        return 0;

    for (i = 0; i < MIM_MAX_ALLOCS; i++) {
        mim_allocs[i].pages = kvmalloc(MIM_SLOTS * sizeof(NvU64), GFP_KERNEL);
        if (!mim_allocs[i].pages)
            goto fail;
        mim_allocs[i].va_space = NULL;
        nv_kthread_q_item_init(&mim_allocs[i].item, apply_decision, &mim_allocs[i]);
    }

    if (nv_kthread_q_init(&mim_q, "uvm_hpcs_mim") != 0)
        goto fail;

    mim_ready = true;
    printk(KERN_INFO "hpcs_mim: online MIM enabled (window %u faults, allocations >= %u MB, stable %u, pin %u, "
           "decay %u ppm, kernel reset %u, capacity %u ppm, unpinned h %u, cpu faults %u, prefetch %u, h map %u, tr cap %u ppm, hysteresis %u ppm, thrash %u ppm, h dr max %u ppm, prefetch quiet %u)\n",
           window_size(), hpcs_mim_min_mb, hpcs_mim_stable, hpcs_mim_pin, hpcs_mim_decay, hpcs_mim_kernel_reset,
           hpcs_mim_capacity, hpcs_mim_unpinned_h, hpcs_mim_cpu_faults, hpcs_mim_prefetch, hpcs_mim_h_map,
           hpcs_mim_tr_cap, hpcs_mim_hysteresis, hpcs_mim_thrash, hpcs_mim_h_dr_max, hpcs_mim_prefetch_quiet);
    return 0;

fail:
    for (i = 0; i < MIM_MAX_ALLOCS; i++) {
        kvfree(mim_allocs[i].pages);
        mim_allocs[i].pages = NULL;
    }
    printk(KERN_ERR "hpcs_mim: init failed, online MIM disabled\n");
    return -ENOMEM;
}

void hpcs_mim_exit(void)
{
    NvU32 i;

    if (!mim_ready)
        return;

    mim_ready = false;
    nv_kthread_q_stop(&mim_q);
    for (i = 0; i < MIM_MAX_ALLOCS; i++) {
        kvfree(mim_allocs[i].pages);
        mim_allocs[i].pages = NULL;
    }
}
