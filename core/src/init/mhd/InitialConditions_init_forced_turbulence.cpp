#include "../InitialConditions_analytical.h"
#include "AnalyticalFormula_base_MHD.hpp"

#include <Kokkos_Random.hpp>

namespace dyablo{

/**
 * Initial conditions for the forced turbulence runs with a default constant field
 **/
struct AnalyticalFormula_init_forced_turbulence_MHD : public AnalyticalFormula_base_MHD
{
  const int    ndim;  
  const real_t gamma0;
  const real_t B0x, B0y, B0z;
  real_t rho_norm;
  real_t T_norm;

  AnalyticalFormula_init_forced_turbulence_MHD( ConfigMap& configMap ) : 
    ndim(configMap.getValue<int>("mesh", "ndim", 2)),
    B0x(configMap.getValue<real_t>("turbulent_forcing", "B0x", 1.0e-3)),
    B0y(configMap.getValue<real_t>("turbulent_forcing", "B0y", 0.0)),
    B0z(configMap.getValue<real_t>("turbulent_forcing", "B0z", 0.0)),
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
    auto rho0 = configMap.getValue<Units::Density>("turbulent_forcing", "rho0");
    rho_norm = rho0.convert_to(code_density);

    const real_t Bx = configMap.getValue<real_t>("turbulent_forcing", "B0x", 1.0e-3);
    const real_t By = configMap.getValue<real_t>("turbulent_forcing", "B0y", 0.0);
    const real_t Bz = configMap.getValue<real_t>("turbulent_forcing", "B0z", 0.0);
    
    const real_t pM = 0.5 * (Bx*Bx+By*By+Bz*Bz);
    const real_t pG = rho_norm * T_norm;

    std::cout << "Beta of the plasma : " << pG / pM << std::endl;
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

    res.Bx = B0x;
    res.By = B0y;
    res.Bz = B0z;
   
    const real_t Em = 0.5 * (B0x*B0x + B0y*B0y + B0z*B0z);
    const real_t p = T_norm * rho_norm;
    res.e_tot = Em + p / (gamma0-1.0);
    
    return res; 
  }
};
} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_init_forced_turbulence_MHD>, 
                 "forced_turbulence_MHD");

