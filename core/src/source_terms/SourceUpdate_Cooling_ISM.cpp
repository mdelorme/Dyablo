#include "SourceUpdate_base.h"

#include "../hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "../hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"

namespace dyablo{

/**
 * @brief Heating/cooling function in the ISM, aims at reproducing CNM and WNM.
 * 
 * Net source : dT/dt = Γ_eff − Λ_eff(T, ρ)
 * 
 * Model is taken from Koyama et al. (2001)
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

  // Cooling related
  real_t Lambda_1;
  real_t Lambda_2;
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
    const real_t Lambda_1_cgs   = 2.0e-19;
    const real_t Lambda_2_cgs   = 2.8e-28;
    const real_t Gamma_heat_cgs = 2.0e-26;   //erg/s

    using ErgPerS   = decltype(Units::erg()/Units::s());
    auto code_erg_s = Units::code_units().getUnit<ErgPerS>();
    Gamma_heat      = (Gamma_heat_cgs * Units::erg()/Units::s()).convert_to(code_erg_s);

    using ErgCm3PerS = decltype(Units::erg()*Units::cm3()/Units::s());
    auto code_erg_cm3 = Units::code_units().getUnit<ErgCm3PerS>();
    
    Lambda_1 = (Lambda_1_cgs * Units::erg()*Units::cm3()/Units::s()).convert_to(code_erg_cm3);
    Lambda_2 = (Lambda_2_cgs * Units::erg()*Units::cm3()/Units::s()).convert_to(code_erg_cm3);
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

    real_t Lambda_1   = this->Lambda_1;
    real_t Lambda_2   = this->Lambda_2;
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

        real_t temp_factor = (gamma0 - 1.0) / (n * kb_code);
        while(t_sub < dt){
            // Current temperature
            real_t Temp = e_int * temp_factor;

            real_t Lambda_T = Lambda_1 * Kokkos::exp(-114800.0 / (Temp + 1000.0)) +
                              Lambda_2 * Kokkos::sqrt(Temp) * Kokkos::exp(-92.0 /Temp);

            real_t net_rate = n * Gamma_heat - n * n * Lambda_T;

            real_t t_cool = Kokkos::fabs(e_int / net_rate);
            real_t dt_sub = Kokkos::fmin(CFL_therm * t_cool, dt - t_sub);

            // Implicit NR
            // Searching e_new so that F(e_new) = e_new - e_int - dt_sub * net_rate(e_new) = 0
            real_t e_new = e_int;
            for (int iter=0; iter<20; ++iter){
                real_t T_new = e_new * temp_factor;

                real_t L_new = Lambda_1 * Kokkos::exp(-114800.0 / (T_new + 1000.0)) +
                               Lambda_2 * Kokkos::sqrt(T_new) * Kokkos::exp(-92.0 /T_new);

                real_t rate_new = n * Gamma_heat - n * n * L_new;

                real_t dL_dT = Lambda_1 * Kokkos::exp(-114800.0 / (T_new + 1000.0))
                                 * (114800.0 / ((T_new + 1000.0) * (T_new + 1000.0)))
                             + Lambda_2 * Kokkos::exp(-92.0 / T_new)
                                 * (0.5 / Kokkos::sqrt(T_new) + Kokkos::sqrt(T_new) * 92.0 / (T_new * T_new));
                
                real_t drate_de = -n * n * dL_dT * temp_factor;

                real_t F  = e_new - e_int - dt_sub * rate_new;
                real_t dF = 1.0 - dt_sub * drate_de;

                real_t delta = F / dF;
                e_new -= delta;

                if (Kokkos::fabs(delta) < 1.0e-8 * Kokkos::fabs(e_new)) break;
            }
            e_int = e_new;
            t_sub += dt_sub;
        }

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