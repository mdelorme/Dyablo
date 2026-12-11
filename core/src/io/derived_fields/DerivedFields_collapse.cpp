#include "DerivedFields_base.h"

#include "foreach_cell/ForeachCell_utils.h"
#include "user_data/FieldAccessor.h"

namespace dyablo {

/**
 * @brief Derived field plugin computing various info for Collapse simulations
 */
class DerivedFields_collapse : public DerivedFields
{
public:

  DerivedFields_collapse(
        ConfigMap& configMap, 
        ForeachCell& foreach_cell,  
        Timers& timers )
  : 
    foreach_cell(foreach_cell),
    ndim(configMap.getValue<int>("mesh", "ndim", 2)),
    gamma0 (configMap.getValue<real_t>("hydro", "gamma0", 5.0/3.0) ),
    G(configMap.getValue<real_t>("gravity", "4_pi_G") / (4.0*M_PI)),
    thermal_jeans( configMap.getValue<bool>("amr", "thermal_jeans", false)),
    jeans_refine( configMap.getValue<real_t>("amr", "jeans_refine", 4.0) ),
    jeans_coarsen( configMap.getValue<real_t>("amr", "jeans_coarsen", 8.0) )
    
  {}
  
  std::vector<std::string> get_fields_names() const {
    return {"Jeans Length", "refinement", "pressure"};
  }

  void compute_derived_fields( OutputArray &out, const UserData &U ) const {
    
    using FieldAccessor = UserData::FieldAccessor;
    using CellIndex = ForeachCell::CellIndex;
    using offset_t = CellIndex::offset_t;

    enum VarIndexIn {IRHO, IETOT, IRHO_VX, IRHO_VY, IRHO_VZ};
    enum VarIndexOut {IJEANS, IREF, IPRESSURE};

    std::vector<FieldAccessor::FieldInfo> fields_info {{"rho", IRHO},
                                                       {"e_tot", IETOT},
                                                       {"rho_vx", IRHO_VX},
                                                       {"rho_vy", IRHO_VY}};
    if (ndim == 3)
      fields_info.push_back({"rho_vz", IRHO_VZ});
    FieldAccessor Uin = U.getAccessor(fields_info);

    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    int ndim = this->ndim;

    auto gamma0 = this->gamma0;
    auto thermal_jeans = this->thermal_jeans;
    auto G = this->G;
    auto jeans_refine = this->jeans_refine;
    auto jeans_coarsen = this->jeans_coarsen;

    foreach_cell.foreach_cell("DerivedFields::divB",
                              Uin.getShape(),
                              CELL_LAMBDA(const CellIndex &iCell) 
    {
      const real_t rho    = Uin.at(iCell, IRHO);
      const real_t e_tot  = Uin.at(iCell, IETOT);
      const real_t rho_vx = Uin.at(iCell, IRHO_VX);
      const real_t rho_vy = Uin.at(iCell, IRHO_VY);
      const real_t rho_vz = (ndim == 2 ? 0.0 : Uin.at(iCell, IRHO_VZ));

      const real_t vx = rho_vx/rho;
      const real_t vy = rho_vy/rho;
      const real_t vz = rho_vz/rho;

      const real_t Ek = 0.5 * rho * (vx*vx+vy*vy+vz*vz);
      const real_t p = (e_tot - Ek) * (gamma0-1.0);
      
      real_t cs2;
      if (thermal_jeans)
        cs2 = gamma0 * p / rho;
      else {
        cs2 = vx*vx+vy*vy+vz*vz;
      }

      auto size = cellmetadata.getCellSize(iCell);
      real_t dh = Kokkos::min(size[IX], size[IY]);
      if (ndim == 3)
        dh = Kokkos::min(dh, size[IZ]);
      real_t refine_len  = jeans_refine  * dh;
      real_t coarsen_len = jeans_coarsen * dh;

      // L > jeans_refine * dh -> L/dh > jeans_refine

      // lambda_J^2 = pi * c_s^2 / (G * rho)
      real_t lambdaJ2 = M_PI * cs2 / (G * rho);
      real_t ref = 0.0;
      if (lambdaJ2 <= refine_len * refine_len)
        ref = 1.0;
      else if (lambdaJ2 > coarsen_len * coarsen_len)
        ref = -1.0;

      out.at(iCell, IJEANS) = sqrt(lambdaJ2 / dh);
      out.at(iCell, IREF) = ref;
      out.at(iCell, IPRESSURE) = p;
    });
  }

private:
  ForeachCell& foreach_cell;
  int ndim;
  real_t gamma0;
  real_t G;
  bool thermal_jeans;
  real_t jeans_refine, jeans_coarsen;
};

} //namespace dyablo

FACTORY_REGISTER(dyablo::DerivedFieldsFactory, 
                 dyablo::DerivedFields_collapse, 
                 "DerivedFields_collapse");