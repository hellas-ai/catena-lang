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
        case 0: case 1: case 3: case 4:
            fprintf(f, "{\"kind\":\"%s\",\"%s\":", v.kind==0 ? "u8" : v.kind==1 ? "u64" : v.kind==3 ? "f32" : "bf16", v.kind<2 ? "value" : "bits");
            crt_u64(f, v.bits); break;
        case 2:
            fputs("{\"kind\":\"nat\",\"limbs\":[", f);
            for(uint64_t j=0; j<v.nat.count; ++j) { if(j) fputc(',', f); crt_u64(f, v.nat.limbs[j]); }
            fputc(']', f); break;
        case 5:
            fputs("{\"kind\":\"grid\",\"blocks\":", f); crt_u64(f, v.grid.blocks);
            fputs(",\"threads\":", f); crt_u64(f, v.grid.threads); break;
        case 6: case 7: case 8:
            fprintf(f, "{\"kind\":\"%s\",\"identity\":", v.kind==6 ? "mem" : v.kind==7 ? "shared" : "buffer");
            crt_u64(f, v.memory.identity); fputs(",\"byte_length\":", f); crt_u64(f, v.memory.bytes); break;
        default: fputs("invalid native result tag\n", stderr); exit(1);
        }
        fputc('}', f);
    }
    fputc(']', f);
}
