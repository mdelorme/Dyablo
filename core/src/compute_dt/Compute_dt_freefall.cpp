#include "Compute_dt_base.h"

#include "hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"
#include <complex>

namespace dyablo {

/**
 * @brief Limiting the timestep on free-fall time
 * 
 * Timestep is take to be at most a fraction (C) of the freefall time tff
 * -> dt = C * tff 
 * with:
 *  . C a constant factor < 1
 *  . tff=sqrt(3pi^2/8 * (1.0/(4piG*rho_max))) = sqrt(3pi^2/(8*4piG*rho_max))
 **/
class Compute_dt_freefall : public Compute_dt
{
public:
  Compute_dt_freefall( ConfigMap& configMap,
                       ForeachCell& foreach_cell,
                       Timers& timers )
  : foreach_cell(foreach_cell),
    cfl(configMap.getValue<real_t>("dt", "freefall_cfl", 0.8)),
    four_pi_G(configMap.getValue<real_t>("gravity", "4_pi_G"))
  {}

  void compute_dt( UserData& U, ScalarSimulationData& scalar_data )
  {
    real_t dt_local;
    dt_local = compute_dt_aux(U, scalar_data);
    
    DYABLO_ASSERT_HOST_RELEASE(dt_local>0, "invalid dt = " << dt_local);

    real_t dt;
    auto communicator = foreach_cell.get_amr_mesh().getMpiComm();
    communicator.MPI_Allreduce(&dt_local, &dt, 1, MpiComm::MPI_Op_t::MIN);

    scalar_data.set<real_t>("dt", dt);
  }

  double compute_dt_aux( UserData& U, ScalarSimulationData& scalar_data )
  {
    using FieldAccessor = UserData::FieldAccessor;
    enum VarIndex {IRHO};
    std::vector<FieldAccessor::FieldInfo> fields_info {{"rho", IRHO}};

    UserData::FieldAccessor Uin = U.getAccessor(fields_info);

    auto four_pi_G = this->four_pi_G;

    real_t inv_dt;
    foreach_cell.reduce_cell( "compute_dt", U.getShape(),
    KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& inv_dt_update )
    {
      const real_t rho = Uin.at(iCell, IRHO);
      inv_dt_update = FMAX(inv_dt_update, 8*four_pi_G*rho / (3.0*M_PI*M_PI) );
    }, Kokkos::Max<real_t>(inv_dt) );

    real_t dt = cfl / Kokkos::sqrt(inv_dt);
    DYABLO_ASSERT_HOST_RELEASE(dt>0, "invalid dt = " << dt);
    return dt;
  }

private:
  ForeachCell& foreach_cell;

  real_t cfl;
  real_t four_pi_G;
};

} // namespace dyablo 

FACTORY_REGISTER( dyablo::Compute_dtFactory, 
                  dyablo::Compute_dt_freefall, 
                  "Compute_dt_freefall" );
