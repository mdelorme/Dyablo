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

  enum VarIndex { IH1 };

  RefineCondition_Schmidt_formula( const Params& params, const UserData& U, ScalarSimulationData& scalar_data )
    : A_refine( params.A_refine ),
      A_coarsen( params.A_coarsen ),
      avg_h1( scalar_data.get<real_t>("avg_h1") ),
      std_h1( scalar_data.get<real_t>("std_h1") ),
      Uin( U.getAccessor( {{"h1", IH1 }} ))
  {}

  template< int ndim >
  KOKKOS_INLINE_FUNCTION
  int getMarker( const ForeachCell::CellIndex& iCell, const ForeachCell::CellMetaData& cells ) const
  {
    const real_t threshold = Kokkos::max(avg_h1, std_h1);
    const real_t local_metric = Uin.at(iCell, IH1) - avg_h1;
    int criterion;
    if( local_metric >= A_refine * threshold )
      criterion = RefineCondition::REFINE;
    else if( local_metric <= A_coarsen * threshold )
      criterion = RefineCondition::COARSEN;
    else
      criterion = RefineCondition::NOCHANGE;

    return criterion;
  }

  real_t A_refine, A_coarsen;
  real_t avg_h1, std_h1;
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