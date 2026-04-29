#include "DerivedFields_base.h"

#include "foreach_cell/ForeachCell_utils.h"
#include "user_data/FieldAccessor.h"

namespace dyablo {

/**
 * @brief Derived field plugin computing various info for ISM simulations
 */
class DerivedFields_ISM : public DerivedFields
{
public:

  DerivedFields_ISM(
        ConfigMap& configMap, 
        ForeachCell& foreach_cell,  
        Timers& timers )
  : 
    foreach_cell(foreach_cell),
    ndim(configMap.getValue<int>("mesh", "ndim", 2)),
    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.666666667)),
    mu_g(configMap.getValue<real_t>("hydro", "mu_g"))
  {}
  
  std::vector<std::string> get_fields_names() const {
    return {"Mach", "cs[km/s]", "vx[km/s]", "vy[km/s]", "vz[km/s]", "T"};
  }

  void compute_derived_fields( OutputArray &out, const UserData &U ) const {
    
    using FieldAccessor = UserData::FieldAccessor;
    using CellIndex = ForeachCell::CellIndex;
    using offset_t = CellIndex::offset_t;

    enum VarIndexIn {IRHO, IRHO_VX, IRHO_VY, IRHO_VZ, IETOT};
    enum VarIndexOut {IMACH, ICS, IVX, IVY, IVZ, ITEMP};

    std::vector<UserData::FieldAccessor::FieldInfo> fields_info {{"rho", IRHO},
                                                                {"e_tot", IETOT},
                                                                {"rho_vx", IRHO_VX},
                                                                {"rho_vy", IRHO_VY}};
    if (ndim == 3)
      fields_info.push_back({"rho_vz", IRHO_VZ});
    FieldAccessor Uin = U.getAccessor(fields_info);

    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    int ndim = this->ndim;

    auto vel_unit_kms = Units::Kilo()*Units::meter() / Units::second();
    auto code_vel     = Units::code_units().getUnit<Units::Velocity>();
    real_t vel_conv   = vel_unit_kms.convert_to(code_vel);
    
    auto Mh   = Units::atomic_mass_unit();
    auto kB   = Units::KBOLTZ();
    auto conv_factor = mu_g * Mh / kB;
    using TempConvUnit = decltype(Units::Kelvin() / Units::cm2() * Units::s2());
    auto code_temp = Units::code_units().getUnit<TempConvUnit>();
    auto temp_conv_factor = conv_factor.convert_to(code_temp);
    
    auto gamma0 = this->gamma0;

    foreach_cell.foreach_cell("DerivedFields::divB",
                              Uin.getShape(),
                              CELL_LAMBDA(const CellIndex &iCell) 
    {
      const real_t rho    = Uin.at(iCell, IRHO);
      const real_t e_tot  = Uin.at(iCell, IETOT);
      const real_t rho_vx = Uin.at(iCell, IRHO_VX);
      const real_t rho_vy = Uin.at(iCell, IRHO_VY);
      const real_t rho_vz = (ndim == 2 ? 0.0 : Uin.at(iCell, IRHO_VZ));
      
      // Getting pressure
      const real_t Ek = 0.5 * (rho_vx*rho_vx + rho_vy*rho_vy + rho_vz*rho_vz) / rho;
      const real_t p = (e_tot - Ek) * (gamma0-1.0);

      const real_t cs = Kokkos::sqrt(gamma0 * p / rho);
      const real_t vx = rho_vx / rho;
      const real_t vy = rho_vy / rho;
      const real_t vz = rho_vz / rho;
      const real_t mach = Kokkos::sqrt(vx*vx+vy*vy+vz*vz)/cs;
      const real_t T = p/rho * temp_conv_factor;

      out.at(iCell, IMACH) = mach;
      out.at(iCell, ICS)   = cs * vel_conv;
      out.at(iCell, IVX)   = vx * vel_conv;
      out.at(iCell, IVY)   = vy * vel_conv;
      out.at(iCell, IVZ)   = vz * vel_conv;
      out.at(iCell, ITEMP) = T;
    });
  }

private:
  ForeachCell& foreach_cell;
  int ndim;
  real_t gamma0;
  real_t mu_g;
 
};

} //namespace dyablo

FACTORY_REGISTER(dyablo::DerivedFieldsFactory, 
                 dyablo::DerivedFields_ISM, 
                 "DerivedFields_ISM");