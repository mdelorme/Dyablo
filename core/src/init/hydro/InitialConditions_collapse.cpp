#include "../InitialConditions_analytical.h"
#include "AnalyticalFormula_base_hydro.hpp"

namespace dyablo{

/**
 * @brief Protostellar collapse in hydro
 * 
 * This class initializes a protostellar collapse in barotropic hydrodynamics
 * as described in Lebreuilly et al. "Protostellar collapse: the conditions to form dust-rich protoplanetary disks",
 * A&A, 2020.
 */
struct AnalyticalFormula_barotropic_collapse : public AnalyticalFormula_base_hydro
{
    const int ndim;
    real_t rho_fac; // rho_outside = rho_in * rho_fac
    real_t M0;      // Total mass inside the collapse radius
    real_t R0;      // Radius of the box 
    real_t xmid, ymid, zmid; // Middle of the box

    AnalyticalFormula_barotropic_collapse( ConfigMap& configMap ) :
        ndim( configMap.getValue<int>("mesh", "ndim", 3) ),
        rho_fac( configMap.getValue<real_t>("collapse", "rho_fac", 1.0e-2))
    {
        DYABLO_ASSERT_HOST_RELEASE(ndim == 3, "Barotropic collapse cannot be run in 2D");
        real_t xmin = configMap.getValue<real_t>("mesh", "xmin", 0.0);
        real_t xmax = configMap.getValue<real_t>("mesh", "xmax", 1.0);
        real_t ymin = configMap.getValue<real_t>("mesh", "ymin", 0.0);
        real_t ymax = configMap.getValue<real_t>("mesh", "ymax", 1.0);
        real_t zmin = configMap.getValue<real_t>("mesh", "zmin", 0.0);
        real_t zmax = configMap.getValue<real_t>("mesh", "zmax", 1.0);

        xmid = 0.5 * (xmin+xmax);
        ymid = 0.5 * (ymin+ymax);
        zmid = 0.5 * (zmin+zmax);

        // Parameters of the run
        auto M0_unit = configMap.getValue<Units::Mass>("collapse", "M0");
        auto T0      = configMap.getValue<Units::Temperature>("hydro", "T0");
        auto mu_g    = configMap.getValue<real_t>("hydro", "mu_g", 2.31);
        auto Mh      = Units::atomic_mass_unit();
        auto kB      = Units::KBOLTZ();
    
        real_t alpha = configMap.getValue<real_t>("collapse", "alpha", 0.25);
        auto R0_unit = (alpha * 2.0 * Units::NEWTON_G() * M0_unit * mu_g*Mh) / (5.0 * kB*T0); 

        M0 = M0_unit.convert_to(Units::code_units().getUnit<Units::Mass>());
        R0 = R0_unit.convert_to(Units::code_units().getUnit<Units::Length>());
        printf("Barotropic collapse init, M0=%lf; R0=%lf\n", M0, R0);
    }

    KOKKOS_INLINE_FUNCTION
    State value( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const
    {
        const real_t ddx = x-xmid;
        const real_t ddy = y-ymid;
        const real_t ddz = z-zmid;
        const real_t r = Kokkos::sqrt(ddx*ddx+ddy*ddy+ddz*ddz);

        const real_t rho_in = M0 / (4.0/3.0 * M_PI * R0*R0*R0);
        const real_t rho_out = rho_in * rho_fac;

        State res;
        res.rho = (r <= R0 ? rho_in : rho_out);
        res.rho_u = 0.0;
        res.rho_v = 0.0;
        res.rho_w = 0.0;
        return res;
    } 
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_barotropic_collapse>, 
                "barotropic_collapse");