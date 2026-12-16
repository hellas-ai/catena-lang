#ifndef CATENA_CORE_H
#define CATENA_CORE_H
#include <stddef.h>
#include <stdint.h>
/* All functions are called on the single core worker thread. Input byte slices
   and handles are borrowed; returned handles/buffers are owned by the caller. */
int catena_initialize(void);
int catena_request(const uint8_t *op, size_t op_len,
                   const uint8_t *payload, size_t payload_len,
                   void *first, void *second, void **out_handle,
                   uint8_t **out_bytes, size_t *out_len);
void catena_release(void *handle);
void catena_buffer_free(uint8_t *buffer);
#endif
