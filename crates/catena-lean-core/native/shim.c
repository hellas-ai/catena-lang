#include "core.h"
#include <lean/lean.h>
#include "trusted-environment.h"
#include <stdlib.h>
#include <string.h>
extern lean_object *initialize_catena__lean_CatenaLean_Api_FFI(uint8_t);
extern lean_object *catena_core_request(lean_object *, lean_object *, lean_object *, lean_object *);
/* Called only by the Lean verifier; no caller-supplied trusted environment. */
lean_object *catena_trusted_environment_config(lean_object *unit) {
    (void)unit;
    return lean_mk_string_from_bytes((const char *)catena_trusted_environment_config_bytes,
                                     sizeof(catena_trusted_environment_config_bytes));
}

lean_object *catena_bundled_trusted_environment(lean_object *unit) {
    (void)unit;
    return lean_mk_string_from_bytes((const char *)catena_trusted_environment, sizeof(catena_trusted_environment));
}
uint8_t catena_test_support_enabled(lean_object *unit) {
    (void)unit;
#ifdef CATENA_TEST_SUPPORT
    return 1;
#else
    return 0;
#endif
}
int catena_initialize(void) {
    lean_object *r = initialize_catena__lean_CatenaLean_Api_FFI(1);
    if (lean_io_result_is_error(r)) { lean_dec(r); return 1; }
    lean_dec(r);
    lean_io_mark_end_initialization();
    return 0;
}
int catena_request(const uint8_t *op, size_t op_len,
                   const uint8_t *payload, size_t payload_len,
                   void *first, void *second, void **out_handle,
                   uint8_t **out_bytes, size_t *out_len) {
    *out_handle = NULL; *out_bytes = NULL; *out_len = 0;
    lean_object *a = first ? first : lean_box(0);
    lean_object *b = second ? second : lean_box(0);
    lean_inc(a); lean_inc(b);
    lean_object *r = catena_core_request(
        lean_mk_string_from_bytes((const char *)op, op_len),
        lean_mk_string_from_bytes((const char *)payload, payload_len), a, b);
    if (lean_io_result_is_error(r)) { lean_dec(r); return 1; }
    lean_object *pair = lean_io_result_get_value(r);
    lean_object *handle = lean_ctor_get(pair, 0);
    lean_object *text = lean_ctor_get(pair, 1);
    size_t n = lean_string_size(text) - 1;
    uint8_t *bytes = malloc(n ? n : 1);
    if (!bytes) { lean_dec(r); return 2; }
    memcpy(bytes, lean_string_cstr(text), n);
    lean_inc(handle);
    *out_handle = handle; *out_bytes = bytes; *out_len = n;
    lean_dec(r);
    return 0;
}
void catena_release(void *handle) { if (handle) lean_dec((lean_object *)handle); }
void catena_buffer_free(uint8_t *buffer) { free(buffer); }
