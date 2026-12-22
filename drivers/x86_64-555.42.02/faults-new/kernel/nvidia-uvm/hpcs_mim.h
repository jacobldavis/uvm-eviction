#ifndef __HPCS_MIM_H__
#define __HPCS_MIM_H__

#include "uvm_forward_decl.h"
#include "uvm_processors.h"

// Online MIM: HELM metrics on the live fault stream, d/m/h placement of large allocations,
// with a pinned slice of one that doesn't fit (enabled with hpcs_online_mim=1)
int hpcs_mim_init(void);
void hpcs_mim_exit(void);
void hpcs_mim_range_created(uvm_va_space_t *va_space, NvU64 start, NvU64 length);
void hpcs_mim_range_destroyed(uvm_va_space_t *va_space, NvU64 start);
void hpcs_mim_va_space_destroyed(uvm_va_space_t *va_space);
void hpcs_mim_record_batch(uvm_gpu_t *gpu, uvm_fault_service_batch_context_t *batch_context);
void hpcs_mim_record_cpu_fault(uvm_va_space_t *va_space, NvU64 addr);

// in uvm_va_block.c: re-sort the range's GPU-resident root chunks after its pin flag changed,
// and count the range's pages resident on a GPU
void hpcs_mim_va_range_mark_resident(uvm_va_range_t *va_range);
NvU64 hpcs_mim_va_range_gpu_pages(uvm_va_range_t *va_range, uvm_processor_id_t gpu_id);

// in uvm_migrate.c: move a pinned range to its GPU
NV_STATUS hpcs_mim_migrate(uvm_va_space_t *va_space,
                           struct mm_struct *mm,
                           NvU64 base,
                           NvU64 length,
                           uvm_processor_id_t dest_id);

// in uvm_policy.c: 'h' sets preferred location CPU + accessed by gpu_id, 'm' unsets both,
// 'd' unsets both and pins the range (its GPU chunks are evicted last), then moves it to the GPU
// if prefetch. 'h' sets accessed by only with h_map. With slice, an 'h' or 'm' range is split there and
// its first slice bytes are pinned like 'd'. gpu_pages gets the range's GPU-resident pages before the change
NV_STATUS hpcs_mim_apply_policy(uvm_va_space_t *va_space,
                                NvU64 base,
                                NvU64 length,
                                uvm_processor_id_t gpu_id,
                                char label,
                                NvU64 slice,
                                bool prefetch,
                                bool h_map,
                                NvU64 *gpu_pages);

#endif
