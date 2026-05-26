#include "SourceUpdate_base.h"

#include "../hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "../hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"

namespace dyablo{

/**
 * @brief Heating/cooling function in the ISM
 * 
 * Net source : dT/dt = Γ_eff − Λ_eff(T, ρ)
 * 
 * For the moment, the toy model is only a power-law :
 *  -         T < 300K  (CNM, stable)   : Λ ∝ T^2
 *  - 300K  < T < 5000K (unstable zone) : Λ ∝ T^0.5
 *  - 5000K < T         (WNM, stable)   : Λ ∝ T^2
 */
template<typename Policy>
class SourceUpdate_ISM_Cooling : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  Timers& timers;

  typename Policy::Params policy_params;

  // Physical parameters
  real_t mu_g;
  real_t gamma0;
  real_t kb_code;
  real_t Mh_code;

  // Cooling related (cgs)
  real_t A_cold;
  real_t A_unstable;
  real_t A_warm;
  real_t Gamma_heat;

  //Numerical parameters
  real_t CFL_therm;
  
public:
  SourceUpdate_ISM_Cooling(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  :  foreach_cell(foreach_cell),
     timers(timers),
     policy_params(Policy::getParams(configMap))
  { 
    auto Mh   = Units::atomic_mass_unit();
    auto kB   = Units::KBOLTZ();
    // Conversion to code units
    using ErgsK      = decltype(Units::erg()/Units::Kelvin());
    using MassUnit   = decltype(Units::g());
    auto code_erg_K   = Units::code_units().getUnit<ErgsK>();
    auto code_mass    = Units::code_units().getUnit<MassUnit>();
    kb_code = kB.convert_to(code_erg_K);
    Mh_code = Mh.convert_to(code_mass);

    mu_g        = configMap.getValue<real_t>("hydro", "mu_g");
    gamma0      = configMap.getValue<real_t>("hydro", "gamma0");
    CFL_therm   = configMap.getValue<real_t>("ism_cooling", "subcycle_cfl",   0.1);
 
    // Cooling related parameters to code units
    const real_t A_cold_cgs     = 2.0e-31;   // T < 300K
    const real_t A_unstable_cgs = 1.039e-27; // 300K < T < 5000K
    const real_t A_warm_cgs     = 2.939e-33; // 5000K < T
    const real_t Gamma_heat_cgs = 2.0e-26;   //erg/s

    using ErgPerS   = decltype(Units::erg()/Units::s());
    auto code_erg_s = Units::code_units().getUnit<ErgPerS>();
    Gamma_heat      = (Gamma_heat_cgs * Units::erg()/Units::s()).convert_to(code_erg_s);

    using ErgCm3PerS = decltype(Units::erg()*Units::cm3()/Units::s());
    auto code_erg_cm3 = Units::code_units().getUnit<ErgCm3PerS>();
    A_cold     = (A_cold_cgs     * Units::erg()*Units::cm3()/Units::s()).convert_to(code_erg_cm3);
    A_unstable = (A_unstable_cgs * Units::erg()*Units::cm3()/Units::s()).convert_to(code_erg_cm3);
    A_warm     = (A_warm_cgs     * Units::erg()*Units::cm3()/Units::s()).convert_to(code_erg_cm3);
}

~SourceUpdate_ISM_Cooling() {}

  template<int ndim>
  void update_aux( UserData &U,
                   ScalarSimulationData &scalar_data,
                   real_t dt) {
    ForeachCell& foreach_cell = this->foreach_cell;

    Policy policy{ policy_params, scalar_data };

    timers.get("Cooling ISM").start();

    UserData::FieldAccessor Uout = policy.getUout(U);

    real_t mu_g      = this->mu_g;
    real_t gamma0    = this->gamma0;
    real_t CFL_therm = this->CFL_therm;
    real_t kb_code   = this->kb_code;
    real_t Mh_code   = this->Mh_code;

    real_t A_cold     = this->A_cold;
    real_t A_unstable = this->A_unstable;
    real_t A_warm     = this->A_warm;
    real_t Gamma_heat = this->Gamma_heat;

    Kokkos::fence();

    foreach_cell.foreach_cell( "Cooling::update", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) {
  
        auto uLoc = policy.getConsState(Uout, iCell_Uout); 
        auto qLoc = policy.consToPrim(uLoc);

        real_t n     = qLoc.rho / (mu_g * Mh_code);
        real_t e_int = qLoc.p / (gamma0 -1.0);

        // Subcycling
        real_t t_sub = 0.0;

        while(t_sub < dt){
            // Current temperature
            real_t Temp = e_int * (gamma0 - 1.0) / (n * kb_code);

            // Cooling function
            real_t Lambda_T;
            if (Temp <= 300.0){
                Lambda_T = A_cold     * Temp * Temp;
            } else if (Temp < 5000.0){
                Lambda_T = A_unstable * Kokkos::sqrt(Temp);
            } else{
                Lambda_T = A_warm     * Temp * Temp;
            }

            real_t net_rate = n * Gamma_heat - n * n * Lambda_T;

            real_t t_cool = Kokkos::fabs(e_int / net_rate);
            real_t dt_sub = Kokkos::fmin(CFL_therm * t_cool, dt - t_sub);

            e_int += dt_sub * net_rate;

            t_sub += dt_sub;
        }

        // Conversion cgs to code unit
        qLoc.p = e_int * (gamma0 - 1.0);
        uLoc   = policy.primToCons(qLoc);
        Uout.at(iCell_Uout, Policy::ConsState::VarIndex::Ie_tot) = uLoc.e_tot;
    });

    timers.get("Cooling ISM").stop();
  }

  void update( UserData &U,
               ScalarSimulationData& scalar_data)
  {
    uint32_t ndim = foreach_cell.getDim();
    real_t dt = scalar_data.get<real_t>("dt");
    if (ndim == 2)
      update_aux<2>(U, scalar_data, dt);
    else
      update_aux<3>(U, scalar_data, dt);
  }
};


class SourceUpdate_ISM_Hydro_Cooling : public SourceUpdate_ISM_Cooling<HyperbolicPolicy_Hydro> {
public:
  using SourceUpdate_ISM_Cooling<HyperbolicPolicy_Hydro>::SourceUpdate_ISM_Cooling;
};

class SourceUpdate_ISM_GLMMHD_Cooling : public SourceUpdate_ISM_Cooling<HyperbolicPolicy_GLMMHD> {
public:
  using SourceUpdate_ISM_Cooling<HyperbolicPolicy_GLMMHD>::SourceUpdate_ISM_Cooling;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_ISM_Hydro_Cooling, 
                  "SourceUpdate_ISM_Hydro_Cooling" );

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_ISM_GLMMHD_Cooling, 
                  "SourceUpdate_ISM_GLMMHD_Cooling" );