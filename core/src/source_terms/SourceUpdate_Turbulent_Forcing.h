#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include "real_type.h"

namespace dyablo {

namespace {
  using complex_t   = Kokkos::complex<real_t>;
  using ComplexView = Kokkos::View<complex_t***, Kokkos::LayoutLeft>;
  using RealView    = Kokkos::View<real_t***, Kokkos::LayoutLeft>;
}

class ForceFieldSingleton {
private:
  ForceFieldSingleton() {};
public:
  enum ComplexComponent {
    IREAL,
    IIMAG,
  };

  ComplexView force_field_k[3];
  int ndim;
  int nkx, nky, nkz;
  real_t turbulence_norm;
  uint64_t seed;
  bool active = false;

  ForceFieldSingleton(const ForceFieldSingleton&) = delete;
  ForceFieldSingleton& operator=(const ForceFieldSingleton&) = delete;

  static RealView complex_to_real_view(ComponentIndex3D dir, ComplexComponent component) {
    auto& ff = get_instance();

    auto ref_view = ff.force_field_k[dir];

    int nkx = ref_view.extent(2);
    int nky = ref_view.extent(1);
    int nkz = ref_view.extent(0);
    
    using GridRange   = Kokkos::MDRangePolicy<Kokkos::Rank<3>>;
    auto range_policy = GridRange({0,0,0}, {nkx, nky, nkz});

    RealView res = RealView("force_field", ref_view.extent(0), ref_view.extent(1), ref_view.extent(2));
    Kokkos::parallel_for("ForceField converting to real_t", range_policy,
      KOKKOS_LAMBDA(int i, int j, int k) {
        res(k, j, i) = (component == IREAL ? ref_view(k, j, i).real() : ref_view(k, j, i).imag());
      });
    return res;
  }

  static ForceFieldSingleton& get_instance() {
    static ForceFieldSingleton singleton;
    return singleton;
  }
};

}