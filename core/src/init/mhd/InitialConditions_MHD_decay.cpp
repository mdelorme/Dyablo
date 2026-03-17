#include "../InitialConditions_analytical.h"
#include "AnalyticalFormula_base_MHD.hpp"

#include <Kokkos_Random.hpp>

namespace dyablo{

/**
 * Initial conditions for decaying magnetized turbulence
 **/
struct AnalyticalFormula_MHD_decay : public AnalyticalFormula_base_MHD
{
  using RNGPool = Kokkos::Random_XorShift64_Pool<>;
  using RNGType = RNGPool::generator_type;

  const int    ndim;
  const int    seed;   
  const int    n_modes;     
  const real_t gamma0;
  const real_t Mach;
  const real_t B0x, B0y, B0z;
  real_t rho_norm;
  real_t T_norm;
  real_t max_dim;

  Kokkos::View<real_t**> phi_n;

  AnalyticalFormula_MHD_decay( ConfigMap& configMap ) : 
    ndim(configMap.getValue<int>("mesh", "ndim", 2)),
    seed(configMap.getValue<int>("decay_turbulence", "seed", 12345)),
    n_modes(configMap.getValue<int>("decay_turbulence", "n_modes")),
    gamma0(configMap.getValue<real_t>("hydro","gamma0", 1.4)),
    Mach(configMap.getValue<real_t>("decay_turbulence", "Mach")),
    B0x(configMap.getValue<real_t>("decay_turbulence", "B0x", 1.0e-6)), // TODO : Avoir des unités propres pour ça.
    B0y(configMap.getValue<real_t>("decay_turbulence", "B0y", 0.0)),
    B0z(configMap.getValue<real_t>("decay_turbulence", "B0z", 0.0))
  {
    auto Mh   = Units::atomic_mass_unit();
    auto kB   = Units::KBOLTZ();

    auto T0   = configMap.getValue<Units::Temperature>("hydro", "T0");
    auto mu_g = configMap.getValue<real_t>("hydro", "mu_g");

    auto Tnorm_unit = T0 * kB / (mu_g * Mh);
    using VelocitySquared = decltype(Units::cm2()/Units::s2());
    auto code_cm2s2 = Units::code_units().getUnit<VelocitySquared>();
    T_norm = Tnorm_unit.convert_to(code_cm2s2);

    std::cout << "TNorm value is " << T_norm << std::endl;

    auto code_density = Units::code_units().getUnit<Units::Density>();
    auto rho0 = configMap.getValue<Units::Density>("decay_turbulence", "rho0");
    rho_norm = rho0.convert_to(code_density);
    max_dim = configMap.getValue<real_t>("mesh", "xmax", 1.0) - configMap.getValue<real_t>("mesh", "xmin", 0.0);
    
    phi_n = Kokkos::View<real_t**>("phase", n_modes, 3);
    init_phi();

    auto phi_n_host = Kokkos::create_mirror_view(phi_n);
    Kokkos::deep_copy(phi_n_host, phi_n);
    std::cout << "Random phases for decay : " << std::endl;
    std::cout << "X\tY\tZ" << std::endl;
    for(int i=0; i < n_modes; ++i)
      std::cout << phi_n_host(i, IX) << "\t" << phi_n_host(i, IY) << "\t" << phi_n_host(i, IZ) << std::endl;
  }

  void init_phi() const {
    Kokkos::MDRangePolicy range({0, 0}, {n_modes, ndim});

    auto phi = this->phi_n;
    RNGPool rand_pool(seed*GlobalMpiSession::get_comm_world().MPI_Comm_rank()+1);

    Kokkos::parallel_for("phase computation", range, 
      KOKKOS_LAMBDA(const int n, const int dim) {
        RNGType rand_gen = rand_pool.get_state();
        phi(n, dim) = (rand_gen.drand() * 2.0 * M_PI);
        rand_pool.free_state(rand_gen);
      });
  }

  using ConsState = HyperbolicPolicy_State_GLMMHD::ConsState;
  using PrimState = HyperbolicPolicy_State_GLMMHD::PrimState;

  KOKKOS_INLINE_FUNCTION
  ConsState value( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const
  {
    ConsState res;
    res.rho = rho_norm;
    res.rho_u = 0.0;
    res.rho_v = 0.0;
    res.rho_w = 0.0;
    constexpr real_t minus_one_third = -1.0/3.0;
    constexpr int n_min = 2;
    for (int nx=n_min; nx < n_modes; nx++) {
      auto kx = nx * 2.0 * M_PI / max_dim;
      for (int ny=n_min; ny < n_modes; ny++) {
        auto ky = ny * 2.0 * M_PI / max_dim;
        if (ndim == 2) {
          auto knorm = Kokkos::sqrt(kx*kx+ky*ky);
          res.rho_u += Kokkos::pow(knorm, minus_one_third) * Kokkos::cos(kx*x + ky*y + phi_n(nx, IX));
          res.rho_v += Kokkos::pow(knorm, minus_one_third) * Kokkos::cos(kx*x + ky*y + phi_n(ny, IY));
        }
        else {
          for (int nz=n_min; nz < n_modes; nz++) {
            auto kz = nz * 2.0 * M_PI / max_dim;
            auto knorm = Kokkos::sqrt(kx*kx+ky*ky+kz*kz);
            res.rho_u += Kokkos::pow(knorm, minus_one_third) * Kokkos::cos(kx*x + ky*y + kz*z + phi_n(nx, IX));
            res.rho_v += Kokkos::pow(knorm, minus_one_third) * Kokkos::cos(kx*x + ky*y + kz*z + phi_n(ny, IY));
            if (ndim == 3)
              res.rho_w += Kokkos::pow(knorm, minus_one_third) * Kokkos::cos(kx*x + ky*y + kz*z + phi_n(nz, IZ));
          }
        }
      }
    }

    real_t vel_norm = Mach * Kokkos::sqrt(T_norm) * Kokkos::pow(n_min*2.0*M_PI/max_dim, 1.0/3.0);
    res.rho_u *= rho_norm * vel_norm;
    res.rho_v *= rho_norm * vel_norm;
    res.rho_w *= rho_norm * vel_norm;
    if (ndim==2)
      res.rho_w = 0.0;
    res.Bx = B0x;
    res.By = B0y;
    res.Bz = B0z;
    const real_t p = T_norm * rho_norm;
    const real_t Ek = 0.5 * (res.rho_u*res.rho_u + res.rho_v*res.rho_v + res.rho_w*res.rho_w) / res.rho;
    const real_t Em = 0.5 * (res.Bx*res.Bx + res.By*res.By + res.Bz*res.Bz);
    res.e_tot = Ek + Em + p / (gamma0-1.0);
    
    return res; 
  }
};
} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_MHD_decay>, 
                 "MHD_decay_turbulence");

