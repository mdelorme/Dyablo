#include "../InitialConditions_analytical.h"
#include "AnalyticalFormula_base_hydro.hpp"

#include <Kokkos_Random.hpp>

namespace dyablo{

/**
 * Initial conditions for decaying turbulence
 **/
struct AnalyticalFormula_init_forced_turbulence : public AnalyticalFormula_base_hydro
{
  using RNGPool = Kokkos::Random_XorShift64_Pool<>;
  using RNGType = RNGPool::generator_type;

  const int    ndim;
  const int    seed;   
  const int    n_modes;     
  const real_t gamma0;
  real_t rho_norm;
  real_t T_norm;

  AnalyticalFormula_init_forced_turbulence( ConfigMap& configMap ) : 
    ndim(configMap.getValue<int>("mesh", "ndim", 2)),
    seed(configMap.getValue<int>("decay_turbulence", "seed", 12345)),
    n_modes(configMap.getValue<int>("decay_turbulence", "n_modes")),
    gamma0(configMap.getValue<real_t>("hydro","gamma0", 1.4))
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
  }

  using ConsState = HyperbolicPolicy_State_Hydro::ConsState;
  using PrimState = HyperbolicPolicy_State_Hydro::PrimState;

  KOKKOS_INLINE_FUNCTION
  ConsState value( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const
  {
    ConsState res;
    res.rho = rho_norm;
    res.rho_u = 0.0;
    res.rho_v = 0.0;
    res.rho_w = 0.0;
   
    const real_t p = T_norm * rho_norm;
    res.e_tot = p / (gamma0-1.0);
    
    return res; 
  }
};
} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_init_forced_turbulence>, 
                 "forced_turbulence");

