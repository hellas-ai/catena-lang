// Host ABI adapter. All result data goes to a private file, leaving program
// stdout/stderr available for diagnostics.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static void crt_check(@GPU@Error_t error) {
    if(error != @GPU@Success) {
        fprintf(stderr, "GPU error: %s\n", @GPU@GetErrorString(error));
        exit(1);
    }
}
static void crt_u64(FILE* f, uint64_t value) {
    fprintf(f, "%llu", static_cast<unsigned long long>(value));
}
static void crt_result(FILE* f, const catena_result& r) {
    fprintf(f, "{\"returned\":%s,\"values\":[", r.returned ? "true" : "false");
    for(uint64_t i=0; i<r.count; ++i) {
        if(i) fputc(',', f);
        const catena_value& v = r.values[i];
        switch(v.kind) {
        case 8:
            if(v.bits > 1) { fputs("invalid native boolean\n", stderr); exit(1); }
            fprintf(f, "{\"kind\":\"bool\",\"value\":%s", v.bits ? "true" : "false"); break;
        case 1: case 3: case 9: case 10:
            fprintf(f, "{\"kind\":\"%s\",\"%s\":", v.kind==1 ? "u64" : v.kind==3 ? "f32" : v.kind==9 ? "u16" : "u32", v.kind==3 ? "bits" : "value");
            crt_u64(f, v.bits); break;
        case 6:
            fputs("{\"kind\":\"mem\",\"identity\":", f);
            crt_u64(f, v.memory.identity); fputs(",\"byte_length\":", f); crt_u64(f, v.memory.bytes); break;
        default: fputs("invalid native result tag\n", stderr); exit(1);
        }
        fputc('}', f);
    }
    fputc(']', f);
}
