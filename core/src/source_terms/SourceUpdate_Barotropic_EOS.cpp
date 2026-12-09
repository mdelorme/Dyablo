#include "SourceUpdate_base.h"

#include "../hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "../hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"

namespace dyablo{

/**
 * @brief Overwriting pressure using barotropic EOS
 *
 * Based on eq (3) of Commerçon et al. "Protostellar collapse: a comparison between smoothed particle
 * hydrodynamics and adaptative mesh refinement calculations", 2008, Astronomy & Astrophysics, vol 482
 */
template<typename Policy>
class SourceUpdate_Barotropic_EOS : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  Timers& timers;

  typename Policy::Params policy_params;
  real_t gamma0; // Adiabatic index
  real_t Cs0;    // Isothermal sound speed
  real_t rho_ad; // Critical density

public:
  SourceUpdate_Barotropic_EOS(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  :  foreach_cell(foreach_cell),
     timers(timers),
     policy_params(Policy::getParams(configMap)),
     gamma0(configMap.getValue<real_t>("hydro", "gamma0", 5.0/3.0))  
     { 
        auto Cs0_unit    = configMap.getValue<Units::Velocity>("hydro", "Cs0");
        auto rho_ad_unit = configMap.getValue<Units::Density>("hydro", "rho_ad");

        Cs0    = Cs0_unit.convert_to(Units::code_units().getUnit<Units::Velocity>());
        rho_ad = rho_ad_unit.convert_to(Units::code_units().getUnit<Units::Density>());
     }

  ~SourceUpdate_Barotropic_EOS() {}

  template<int ndim>
  void update_aux( UserData &U, ScalarSimulationData &scalar_data) {
    ForeachCell& foreach_cell = this->foreach_cell;

    Policy policy{ policy_params, scalar_data };

    timers.get("Cooling Instant").start();

    auto Cs0    = this->Cs0;
    auto rho_ad = this->rho_ad;
    auto gamma0 = this->gamma0;

    UserData::FieldAccessor Uout = policy.getUout(U);
                    
    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    foreach_cell.foreach_cell( "Cooling::update", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) {
  
        auto uLoc = policy.getConsState(Uout, iCell_Uout); 
        auto qLoc = policy.consToPrim(uLoc);

        qLoc.p = qLoc.rho * Cs0*Cs0*(1.0 + Kokkos::pow(qLoc.rho/rho_ad, gamma0-1.0));
        uLoc = policy.primToCons(qLoc);
        Uout.at(iCell_Uout, Policy::ConsState::VarIndex::Ie_tot) = uLoc.e_tot;
    });

    timers.get("Cooling Instant").stop();
  }

  void update( UserData &U,
               ScalarSimulationData& scalar_data)
  {
    uint32_t ndim = foreach_cell.getDim();
    if (ndim == 2)
      update_aux<2>(U, scalar_data);
    else
      update_aux<3>(U, scalar_data);
  }
};


class SourceUpdate_Barotropic_Hydro_EOS : public SourceUpdate_Barotropic_EOS<HyperbolicPolicy_Hydro> {
public:
  using SourceUpdate_Barotropic_EOS<HyperbolicPolicy_Hydro>::SourceUpdate_Barotropic_EOS;
};

class SourceUpdate_Barotropic_GLMMHD_EOS : public SourceUpdate_Barotropic_EOS<HyperbolicPolicy_GLMMHD> {
public:
  using SourceUpdate_Barotropic_EOS<HyperbolicPolicy_GLMMHD>::SourceUpdate_Barotropic_EOS;
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Barotropic_Hydro_EOS, 
                  "SourceUpdate_Barotropic_Hydro_EOS" );

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Barotropic_GLMMHD_EOS, 
                  "SourceUpdate_Barotropic_GLMMHD_EOS" );