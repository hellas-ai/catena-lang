// Independent test-only E4M3 decoder and nearest-even finite-saturating encoder.
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>

float from_bits(uint32_t bits) {float value; std::memcpy(&value,&bits,4); return value;}
uint32_t bits(float value) {uint32_t result; std::memcpy(&result,&value,4); return result;}
float decode(uint8_t byte) {
    unsigned magnitude=byte&127, exponent=magnitude>>3, mantissa=magnitude&7;
    if (magnitude==127) return std::numeric_limits<float>::quiet_NaN();
    float value=exponent ? std::ldexp(float(8+mantissa),int(exponent)-10)
                         : std::ldexp(float(mantissa),-9);
    return byte&128 ? -value : value;
}
uint8_t encode(float value) {
    if (std::isnan(value)) return 127;
    unsigned sign=std::signbit(value)?128:0;
    double magnitude=std::fabs(double(value));
    if (magnitude>=448) return uint8_t(sign|126);
    unsigned closest=0;
    double distance=magnitude;
    for (unsigned candidate=1; candidate<=126; ++candidate) {
        double error=std::fabs(magnitude-double(decode(candidate)));
        if (error<distance || (error==distance && !(candidate&1))) {
            closest=candidate; distance=error;
        }
    }
    return uint8_t(sign|closest);
}
void same(float actual,float expected) {
    assert((std::isnan(actual)&&std::isnan(expected)) || bits(actual)==bits(expected));
}
