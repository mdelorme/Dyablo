#include "RefineCondition_helper.h"

#include "user_data/FieldAccessor.h"
#include "foreach_cell/ForeachCell.h"
#include "particles/ParticleUpdate.h"

namespace dyablo {

class RefineCondition_density_formula
{
public:
  struct Params
  {
    Params( ConfigMap& configMap )
    : density_coarsen( configMap.getValue<real_t>("amr", "density_coarsen", 0.1)),
      density_refine( configMap.getValue<real_t>("amr", "density_refine", 1.0))
    {}

    real_t density_coarsen, density_refine;
    std::string rho_field_name = "rho";
  };

  enum VarIndex { Irho };

  RefineCondition_density_formula( const Params& params, const UserData& U, ScalarSimulationData& scalar_data )
    : density_coarsen( params.density_coarsen ),
      density_refine( params.density_refine ),
      Uin( U.getAccessor( {{params.rho_field_name, Irho  }} ))
  {}

  template< int ndim >
  KOKKOS_INLINE_FUNCTION
  int getMarker( const ForeachCell::CellIndex& iCell, const ForeachCell::CellMetaData& cells ) const
  {
    const real_t local_density = Uin.at(iCell, Irho);
    
    int criterion;
    if( local_density > density_refine )
      criterion = RefineCondition::REFINE;
    else if( local_density <= density_coarsen )
      criterion = RefineCondition::COARSEN;
    else
      criterion = RefineCondition::NOCHANGE;

    return criterion;
  }

  real_t density_coarsen, density_refine;
  UserData::FieldAccessor Uin;
};

/// Alias for template specialization 
class RefineCondition_density
  : public RefineCondition_helper<RefineCondition_density_formula>
{
protected:
  std::unique_ptr<ParticleUpdate> particle_update_density;

public:
  RefineCondition_density( ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : RefineCondition_helper( configMap, foreach_cell, timers )
  {
    std::string particle_update_density_id = configMap.getValue<std::string>("particles", "update_density", "none");
    particle_update_density = ParticleUpdateFactory::make_instance( particle_update_density_id,
      configMap,
      foreach_cell,
      timers
    );
  }

  void mark_cells( UserData& U, ScalarSimulationData& scalar_data )
  {
    std::string field_name = "rho";
    if (particle_update_density) {
      if (!U.has_field("rho_g"))
        U.new_fields({"rho_g"});
      particle_update_density->update( U, scalar_data );
      field_name = "rho_g";
    }

    refineCondition_formula_params.rho_field_name = field_name;

    RefineCondition_helper::mark_cells(U, scalar_data);

    if (particle_update_density)
      U.delete_field( field_name );
  }

};

} // namespace dyablo 

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_density, "RefineCondition_density" );