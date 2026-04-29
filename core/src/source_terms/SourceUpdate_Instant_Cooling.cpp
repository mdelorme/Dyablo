#include "SourceUpdate_base.h"

#include "../hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "../hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"

namespace dyablo{

/**
 * @brief Infinitely fast cooling
 * 
 * Cooling that acts instantly, modifying the temperature/energy
 */
template<typename Policy>
class SourceUpdate_Instant_Cooling : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  Timers& timers;

  typename Policy::Params policy_params;
  real_t temperature_conv_factor;
public:
  SourceUpdate_Instant_Cooling(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  :  foreach_cell(foreach_cell),
     timers(timers),
     policy_params(Policy::getParams(configMap))
  { 
    auto Mh   = Units::atomic_mass_unit();
    auto kB   = Units::KBOLTZ();
    auto T0   = configMap.getValue<Units::Temperature>("hydro", "T0");
    auto mu_g = configMap.getValue<real_t>("hydro", "mu_g");

    auto conv_factor = T0 * kB / (mu_g * Mh);
    using VelocitySquared = decltype(Units::cm2()/Units::s2());
    auto code_L2Tm2 = Units::code_units().getUnit<VelocitySquared>(); 
    temperature_conv_factor = conv_factor.convert_to(code_L2Tm2);

    {
      using ErgsK = decltype(Units::erg()/Units::Kelvin());
      auto code_erg_K = Units::code_units().getUnit<ErgsK>();
      using MassUnit = decltype(Units::g());
      auto code_g     = Units::code_units().getUnit<MassUnit>();
      real_t kb_cgs = kB.convert_to(code_erg_K);
      real_t Mh_cgs = Mh.convert_to(code_g);
      std::cout << "kB = " << kb_cgs << "; Mh = " << Mh_cgs << std::endl;
    }

    std::cout << "Temperature conversion factor is " << temperature_conv_factor << std::endl;
  }

  ~SourceUpdate_Instant_Cooling() {}

  template<int ndim>
  void update_aux( UserData &U,
                   ScalarSimulationData &scalar_data,
                   real_t dt) {
    ForeachCell& foreach_cell = this->foreach_cell;

    Policy policy{ policy_params, scalar_data };

    timers.get("Cooling Instant").start();

    UserData::FieldAccessor Uout = policy.getUout(U);
                    
    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    auto temperature_conv_factor = this->temperature_conv_factor;
    Kokkos::fence();

    foreach_cell.foreach_cell( "Cooling::update", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) {
  
        auto uLoc = policy.getConsState(Uout, iCell_Uout); 
        auto qLoc = policy.consToPrim(uLoc);

        qLoc.p = qLoc.rho * temperature_conv_factor;
        uLoc = policy.primToCons(qLoc);
        Uout.at(iCell_Uout, Policy::ConsState::VarIndex::Ie_tot) = uLoc.e_tot;
    });

    timers.get("Cooling Instant").stop();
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


class SourceUpdate_Instant_Hydro_Cooling : public SourceUpdate_Instant_Cooling<HyperbolicPolicy_Hydro> {
public:
  using SourceUpdate_Instant_Cooling<HyperbolicPolicy_Hydro>::SourceUpdate_Instant_Cooling;
};

class SourceUpdate_Instant_GLMMHD_Cooling : public SourceUpdate_Instant_Cooling<HyperbolicPolicy_GLMMHD> {
public:
  using SourceUpdate_Instant_Cooling<HyperbolicPolicy_GLMMHD>::SourceUpdate_Instant_Cooling;
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Instant_Hydro_Cooling, 
                  "SourceUpdate_Instant_Hydro_Cooling" );

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Instant_GLMMHD_Cooling, 
                  "SourceUpdate_Instant_GLMMHD_Cooling" );