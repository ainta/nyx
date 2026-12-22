#pragma once
// Numerical contract on ordinary coefficient residues after INTT. The input is
// a specific top-2 grid of the public n32sph preset. No secret key operations.
#include "core.hpp"
namespace cj {
using namespace bz;
constexpr u R=156499969;
using wide=unsigned __int128;
using swide=__int128;
static_assert(U==268042241u&&V0==265420801u&&P==(l)U*V0);
BOTH l nearest(double x){
#ifdef __CUDA_ARCH__
    return __double2ull_rn(x);
#else
    return l(std::nearbyint(x));
#endif
}
// q2 digit t=floor(x/R), reconstructed modulo P. For each of the two
// p-primes compute (x-r)/R in that field. R < both primes.
BOTH l start32(u a,u b,u r){
    u a1=mul<U>(sub<U>(a,r),mf<U>(power(R,U-2,U)));
    u b1=mul<V0>(sub<V0>(b,r),mf<V0>(power(R,V0-2,V0)));
    l t=join<U,V0>(a1,b1);
    l y=nearest(double(t)*(double(Q)/P)+double(r)*(double(Q)/P/R));
    // The signed low word is the complete difference in this range. The
    // provisional answer can be a few units off. Always finish exactly.
    swide d=swide(P)*R;
    swide delta=swide(int64_t(t*Q-y*P))*R+swide(r)*Q;
    for(int j=0;j<5;j++){
        int s=int(delta>d/2)-int(delta< -d/2);
        y+=s;delta-=swide(s)*d;
    }
    return y>=Q?y-Q:y;
}
// Q to P. Rounding via a normalized quotient of two unsigned words.
// Direct nearest is not exact here because the result exceeds 2^53.
// Get the quotient in units of 32 and fix the signed residual.
BOTH l end32(l x){
    l y=nearest(double(x)*(double(P)/(Q*32)))<<5;
    int64_t delta=int64_t(x*P-y*Q);
    int64_t q=delta>=0?(delta+int64_t(Q)/2)/int64_t(Q):-((-delta+int64_t(Q)/2)/int64_t(Q));
    y+=q;
    return y>=P?y-P:y;
}
}
