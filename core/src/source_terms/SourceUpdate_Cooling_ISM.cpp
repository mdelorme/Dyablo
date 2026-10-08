#include "SourceUpdate_base.h"

#include "../hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "../hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"

namespace dyablo{

/**
 * @brief Heating/cooling function in the ISM, aims at reproducing CNM and WNM.
 * 
 * Net source : de/dt = n_H * Gamma_eff - n_H^2 * Lambda_eff(T)
 * 
 * @cite Audit & Hennebelle 2005, A&A 433, 1 
 * @cite Wolfire et al. 1995-2003, ApJ 587, 278
 * 
 * Inspired from Ramses' cooling_module_ism.f90 (subroutines cooling_low and cooling_high)
 * 
 * WARNING : n_H is taken equal to n ie the fluid is considered to be pure atomic hydrogen.
 */

KOKKOS_INLINE_FUNCTION
real_t ism_cooling_high_cgs(real_t T, real_t n)
{
  // Dopita & Sutherland 2003, ApJ 583, 124
  // No heating term : above 10^4 K, the gas is assumed to be fully ionized and cooling is dominated by metal lines.
  real_t logT = Kokkos::log10(T);
  real_t cold;
  if      (logT < 4.0)  cold = 0.1343*logT*logT*logT - 1.3906*logT*logT + 5.1554*logT - 31.967;
  else if (logT < 4.25) cold = 12.64*logT - 75.56;
  else if (logT < 4.35) cold = -0.3*logT - 20.565;
  else if (logT < 4.9)  cold = 1.745*logT - 29.463;
  else if (logT < 5.4)  cold = -20.9125;
  else if (logT < 5.9)  cold = -1.795*logT - 11.219;
  else if (logT < 6.2)  cold = -21.8095;
  else if (logT < 6.7)  cold = -1.261*logT - 13.991;
  else                  cold = -22.44;
  cold = -Kokkos::pow(10.0, cold);
  return n * n * cold; // erg/s/cm^3
}

KOKKOS_INLINE_FUNCTION
real_t ism_cooling_low_cgs(real_t T, real_t n, real_t G0)
{
  // T < 10035K branch, see Woldire et al. 2003, ApJ 587, 278
  real_t ne = 2.4e-3 * Kokkos::pow(T/100.0, 0.25) / 0.5;
  real_t x = ne / n;

  // We assume that if x is over 1.d-4 then it is dominated by oxygen and that the minimal
  // value is given by the carbon and is 3.5e-4 * depletion * density
  x = Kokkos::fmin(x, 0.1);
  x = Kokkos::fmax(x, 3.5e-4*0.4);

  // Fine structure of CII and OI, see Wolfire et al. 2003, ApJ 587, 278
  real_t cold_cII = 92.0*1.38e-16*2.0
    *(2.8e-7*Kokkos::pow(T/100.0, -0.5)*x + 8.0e-10*Kokkos::pow(T/100.0, 0.07))
    *3.5e-4*0.4*Kokkos::exp(-92.0/T);

  real_t cold_o = 1.0e-26*Kokkos::sqrt(T)*(24.0*Kokkos::exp(-228.0/T) + 7.0*Kokkos::exp(-326.0/T));
  cold_o       *= 4.5e-4; // Oxygen abundance

  // Lyman alpha cooling (Spitzer 1978, Physical Processes in the Interstellar Medium)
  // WARNING : only valid when there is no RT
  real_t cold_h = 7.3e-19*x*Kokkos::exp(-118400.0/T);

  // Metastable transitions (Hollenbach & McKee 1989, ApJ 342, 306)
  real_t cold_cII_m = 6.2e4*1.38e-16
    *(2.3e-8*Kokkos::pow(T/10000.0, -0.5)*x + 1.0e-12)
    *Kokkos::exp(-6.2e4/T)*3.5e-4*0.4;

  real_t cold_o_m;
  if (T <= 1.0e4) {
    real_t p57 = Kokkos::pow(T/10000.0, 0.57);
    cold_o_m  = 2.3e4*1.38e-16/3.0*(5.1e-9*p57*x + 1.0e-12)*Kokkos::exp(-2.3e4/T);
    cold_o_m += 4.9e4*1.38e-16/3.0*(2.5e-9*p57*x + 1.0e-12)*Kokkos::exp(-4.9e4/T);
    cold_o_m += 2.6e4*1.38e-16    *(5.2e-9*p57*x + 1.0e-12)*Kokkos::exp(-2.6e4/T);
  } else {
    cold_o_m  = 2.3e4*1.38e-16/3.0*(5.1e-9*Kokkos::pow(T/10000.0, 0.17)*x + 1.0e-12)*Kokkos::exp(-2.3e4/T);
    cold_o_m += 4.9e4*1.38e-16/3.0*(2.5e-9*Kokkos::pow(T/10000.0, 0.13)*x + 1.0e-12)*Kokkos::exp(-4.9e4/T);
    cold_o_m += 2.6e4*1.38e-16    *(5.2e-9*Kokkos::pow(T/10000.0, 0.15)*x + 1.0e-12)*Kokkos::exp(-2.6e4/T);
  }
  cold_o_m *= 4.5e-4; // Oxygen abundance

  real_t cold = cold_cII + cold_h + cold_o + cold_o_m + cold_cII_m; // Sum of all cooling contributions

  // Photoelectric heating, see Wolfire et al. 1995, ApJ 443, 152
  real_t param    = G0*Kokkos::sqrt(T)/(n*x);
  real_t epsilon  = 4.9e-2/(1.0 + Kokkos::pow(param/1925.0, 0.73));
  epsilon        += 3.7e-2*Kokkos::pow(T/1.0e4, 0.7)/(1.0 + param/5.0e3);
  real_t hot      = 1.0e-24*epsilon*G0;

  // Recombination cooling on positively charged grains
  real_t bet = 0.74/Kokkos::pow(T, 0.068);
  real_t cold_rec = 4.65e-30*Kokkos::pow(T, 0.94)*Kokkos::pow(param, bet)*x;

  return hot*n - n*n*(cold + cold_rec); // erg/s/cm^3
}

KOKKOS_INLINE_FUNCTION
real_t ism_net_rate_cgs(real_t T, real_t n, real_t G0)
{
  if (T < 10035.0) return ism_cooling_low_cgs(T, n, G0);
  else             return ism_cooling_high_cgs(T, n);
}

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
  real_t G0;

  // Cooling related : unit conversion factors
  // nH_conv   : multiplied by rho, gives n_H in cm^-3
  // rate_conv : multiply a cgs rate (erg/s/cm^3) to get code units
  real_t nH_conv;
  real_t rate_conv;
  
  //Numerical parameters
  real_t varrel;    // max target relative abs(dT/T) per substep (hardcoded in RAMSES, 0.2)
  real_t vardt;     // dt growth factor epr substep when eps << varrel (hardcoded in RAMSES, 10^0.1)
  real_t eps_init;  // very first finite difference (hardcoded in RAMSES, 1e-5)
  real_t eps_floor; // not in RAMSES, see in update_aux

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
    G0          = configMap.getValue<real_t>("ism_cooling", "G0", 1.0/1.7); // G0 is the UV flux compared to the one given by Habing et Draine
                                                                            // Same convention as in Ramses
    varrel      = configMap.getValue<real_t>("ism_cooling", "varrel",     0.2);
    eps_init    = configMap.getValue<real_t>("ism_cooling", "eps_init",   1.0e-5);
    eps_floor   = configMap.getValue<real_t>("ism_cooling", "eps_floor",  1.0e-12);
    vardt       = Kokkos::pow(10.0, 0.1);

    // Unit conversion for the physically parametrized cooling function
    using ErgCm3sInv  = decltype(Units::erg()/Units::cm3()/Units::s());
    auto code_rate    = Units::code_units().getUnit<ErgCm3sInv>();
    auto code_density = Units::code_units().getUnit<dyablo::Units::Density>();

    real_t mH_g       = Mh.convert_to(Units::g());
    real_t rho_to_cgs = code_density.convert_to(Units::g()/Units::cm3());
    nH_conv   = rho_to_cgs / (mu_g * mH_g);
    rate_conv = (Units::erg()/Units::cm3()/Units::s()).convert_to(code_rate);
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
    real_t kb_code   = this->kb_code;
    real_t Mh_code   = this->Mh_code;
    real_t G0        = this->G0;

    real_t nH_conv      = this->nH_conv;
    real_t rate_conv    = this->rate_conv;

    real_t varrel    = this->varrel;
    real_t vardt     = this->vardt;
    real_t eps_init  = this->eps_init;
    real_t eps_floor = this->eps_floor;

    Kokkos::fence();

    foreach_cell.foreach_cell( "Cooling::update", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) {
  
        auto uLoc = policy.getConsState(Uout, iCell_Uout); 
        auto qLoc = policy.consToPrim(uLoc);

        real_t n     = qLoc.rho / (mu_g * Mh_code);
        real_t nH    = qLoc.rho * nH_conv; // cm^-3
        real_t e_int = qLoc.p / (gamma0 -1.0);

        real_t alpha_ct = n * kb_code / (gamma0 - 1.0);  
        real_t Temp = e_int / alpha_ct;             

        real_t eps    = eps_init;
        real_t time   = 0.0;
        real_t dt_sub = 0.0;
        int    iter   = 0;

        while (time < dt){
        // Exactly as in Ramses, see subroutine calc_temp
          real_t Temp_old = Temp;

          real_t ref    = ism_net_rate_cgs(Temp, nH, G0) * rate_conv;
          real_t ref2   = ism_net_rate_cgs(Temp*(1.0+eps), nH, G0) * rate_conv;
          real_t dRefdT = (ref2 - ref) / (Temp*eps);

          if (iter == 0){
                dt_sub = (dRefdT != 0.0) ? Kokkos::fabs(0.1*alpha_ct/dRefdT) : 0.1*dt;
                real_t dt_max = dt - time;
                if (dt_sub > 0.7*dt_max) dt_sub = dt_max*(1.0 + 1.0e-12);
          }

          real_t dTemp = ref / (alpha_ct/dt_sub - dRefdT);

          // eps_floor is not in Ramses, but it isn't impossible for eps to hit exactly 0 
          // to machine precision, and the next dRef/dT uses a division by eps...
          eps = Kokkos::fmax(Kokkos::fabs(dTemp/Temp), eps_floor);

          if (eps > varrel) dTemp = varrel*Temp_old*dTemp/Kokkos::fabs(dTemp);

          Temp = Temp_old + dTemp;

          iter += 1;
          time += dt_sub;
          dt_sub = vardt*varrel*dt_sub / Kokkos::fmax(vardt*eps, varrel);
          real_t dt_max = dt - time;
          if (dt_sub > 0.7*dt_max) dt_sub = dt_max*(1.0 + 1.0e-12);
        }

        e_int = Temp * alpha_ct;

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