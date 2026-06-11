#include "refine_condition/RefineCondition_helper.h"

#include "foreach_cell/ForeachCell.h"
#include "particles/ParticleUpdate.h"
#include "user_data/FieldAccessor.h"

namespace dyablo {

class RefineCondition_Schmidt_formula
{
public:
  struct Params
  {
    Params( ConfigMap& configMap )
    : A_refine(  configMap.getValue<real_t>("amr", "Schmidt_A_refine", 1.0)),
      A_coarsen( configMap.getValue<real_t>("amr", "Schmidt_A_coarsen", 0.1))
    {}

    real_t A_refine, A_coarsen;
  };

  enum VarIndex { IH1, IH2 };

  RefineCondition_Schmidt_formula( const Params& params, const UserData& U, ScalarSimulationData& scalar_data )
    : A_refine( params.A_refine ),
      A_coarsen( params.A_coarsen ),
      avg_h1( scalar_data.get<real_t>("avg_h1") ),
      std_h1( scalar_data.get<real_t>("std_h1") ),
      avg_h2( scalar_data.get<real_t>("avg_h2") ),
      std_h2( scalar_data.get<real_t>("std_h2") ),
      Uin( U.getAccessor( {{"h1", IH1 },
                           {"h2", IH2 }} ))
  {}

  template< int ndim >
  KOKKOS_INLINE_FUNCTION
  int getMarker( const ForeachCell::CellIndex& iCell, const ForeachCell::CellMetaData& cells ) const
  {
    const real_t treshold1    = Kokkos::max(avg_h1, std_h1);
    const real_t fluct_h1     = Uin.at(iCell, IH1) - avg_h1;

    const real_t treshold2    = Kokkos::max(Kokkos::abs(avg_h2), std_h2);
    const real_t fluct_h2     = Uin.at(iCell, IH2) - avg_h2;

    bool refine  = (fluct_h1 >= A_refine * treshold1) || 
                   (fluct_h2 >= A_refine * treshold2);
    bool coarsen = (fluct_h1 <= A_coarsen * treshold1) && 
                   (fluct_h2 <= A_coarsen * treshold2);

    if (refine)  return RefineCondition::REFINE;
    if (coarsen) return RefineCondition::COARSEN;
    return RefineCondition::NOCHANGE;
  }

  real_t A_refine, A_coarsen;
  real_t avg_h1, std_h1;
  real_t avg_h2, std_h2;
  UserData::FieldAccessor Uin;
};

/// Alias for template specialization 
class RefineCondition_Schmidt
  : public RefineCondition_helper<RefineCondition_Schmidt_formula>
{
public:
  RefineCondition_Schmidt( ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : RefineCondition_helper( configMap, foreach_cell, timers ) {}

  void mark_cells( UserData& U, ScalarSimulationData& scalar_data )
  {
    if (!scalar_data.has<real_t>("avg_h1"))
      return;

    RefineCondition_helper::mark_cells(U, scalar_data);
  }

};

} // namespace dyablo 

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_Schmidt, "RefineCondition_Schmidt" );