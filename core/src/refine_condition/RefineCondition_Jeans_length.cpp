#include "refine_condition/RefineCondition_helper.h"

#include "foreach_cell/ForeachCell.h"
#include "particles/ParticleUpdate.h"

namespace dyablo {

/**
 * @brief Refinement condition that forces to have a minimum number of points per Jeans length
 * 
 * Jeans length is computed as 
 * 
 * \f[
 * \lambda_J = \sqrt{\dfrac{v^2\pi}{G\rho} }
 * \]
 * 
 * with \f$v$\ being either the velocity of the fluid, or for a thermal Jeans length the speed of sound \f$c_s=\sqrt{\gamma P/\rho}\$
 */
class RefineCondition_Jeans_length_formula
{
public:
  struct Params
  {
    Params( ConfigMap& configMap )
    : ndim(configMap.getValue<int>("mesh", "ndim", 3)),
      thermal_jeans( configMap.getValue<bool>("amr", "thermal_jeans", false) ),
      gamma0 (configMap.getValue<real_t>("hydro", "gamma0", 5.0/3.0) ),
      jeans_refine( configMap.getValue<real_t>("amr", "jeans_refine", 4.0) ),
      jeans_coarsen( configMap.getValue<real_t>("amr", "jeans_coarsen", 8.0) ),
      G(configMap.getValue<real_t>("gravity", "4_pi_G") / (4.0*M_PI))
    {}

    int ndim;
    bool thermal_jeans;

    real_t gamma0;
    real_t jeans_refine, jeans_coarsen, G;
  };

  enum VarIndexIdeal { Irho, Ie_tot, Irho_u, Irho_v, Irho_w };

  RefineCondition_Jeans_length_formula( const Params& params, const UserData& U, ScalarSimulationData& scalar_data )
    : thermal_jeans( params.thermal_jeans ),
      gamma0( params.gamma0 ),
      jeans_refine( params.jeans_refine ),
      jeans_coarsen( params.jeans_coarsen) ,
      G ( params.G )
      
  {
    std::vector<UserData::FieldAccessor::FieldInfo> field_info {{ "rho"   , Irho},
                                                                { "e_tot" , Ie_tot},
                                                                { "rho_vx", Irho_u},
                                                                { "rho_vy", Irho_v}};
    
    int ndim = params.ndim;
    if (ndim == 3)
      field_info.push_back({"rho_vz", Irho_w});
    
    Uin = U.getAccessor(field_info);
  }

  template< int ndim >
  KOKKOS_INLINE_FUNCTION
  int getMarker( const ForeachCell::CellIndex& iCell, const ForeachCell::CellMetaData& cells ) const
  {
    auto size = cells.getCellSize(iCell);
    auto rho = Uin.at(iCell, Irho);
    real_t vx = Uin.at(iCell, Irho_u) / rho;
    real_t vy = Uin.at(iCell, Irho_v) / rho;
    real_t vz = (ndim == 3 ? Uin.at(iCell, Irho_w) / rho : 0.0);

    real_t lambdaJ2 = M_PI / (G*rho);
    if (thermal_jeans) {
      const real_t e_tot = Uin.at(iCell, Ie_tot);
      const real_t Ek = 0.5 * rho * (vx*vx+vy*vy+vz*vz);
      const real_t p = (e_tot - Ek) * (gamma0-1.0);
      lambdaJ2 *= gamma0 * p / rho;
    }
    else {
      lambdaJ2 *= vx*vx+vy*vy+vz*vz;
    }

    real_t dh = Kokkos::min(size[IX], size[IY]);
    if (ndim == 3)
      dh = Kokkos::min(dh, size[IZ]);
    real_t refine_len  = jeans_refine  * dh;
    real_t coarsen_len = jeans_coarsen * dh;

    int criterion;
    if( lambdaJ2 <= refine_len * refine_len )
      criterion = RefineCondition::REFINE;
    else if( lambdaJ2 > coarsen_len * coarsen_len )
      criterion = RefineCondition::COARSEN;
    else
      criterion = RefineCondition::NOCHANGE;

    return criterion;
  }

  bool thermal_jeans;
  real_t gamma0;
  real_t jeans_refine, jeans_coarsen, G;
  UserData::FieldAccessor Uin;
};

/// Alias for template specialization 
class RefineCondition_Jeans_length
  : public RefineCondition_helper<RefineCondition_Jeans_length_formula>
{
protected:
  std::unique_ptr<ParticleUpdate> particle_update_density;

public:
  RefineCondition_Jeans_length( ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : RefineCondition_helper( configMap, foreach_cell, timers )
  {}

  void mark_cells( UserData& U, ScalarSimulationData& scalar_data )
  {
    RefineCondition_helper::mark_cells(U, scalar_data);
  }

};

} // namespace dyablo 

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_Jeans_length, "RefineCondition_Jeans_length" );