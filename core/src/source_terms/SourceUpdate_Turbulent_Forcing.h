#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include "real_type.h"

namespace dyablo {

namespace {
  using complex_t = Kokkos::complex<real_t>;
  using ComplexView = Kokkos::View<complex_t***>;
}

class ForceFieldSingleton {
private:
  ForceFieldSingleton() {};
public:
  ComplexView force_field_k[3];
  int ndim;
  real_t turbulence_norm;
  uint64_t seed;

  ForceFieldSingleton(const ForceFieldSingleton&) = delete;
  ForceFieldSingleton& operator=(const ForceFieldSingleton&) = delete;

  static ForceFieldSingleton& get_instance() {
    static ForceFieldSingleton singleton;
    return singleton;
  }
};

}