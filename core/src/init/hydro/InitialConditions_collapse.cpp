#include "../InitialConditions_analytical.h"
#include "AnalyticalFormula_base_hydro.hpp"

namespace dyablo{

/**
 * @brief Protostellar collapse in hydro
 * 
 * This class initializes a protostellar collapse in hydrodynamics
 * as described in Lebreuilly et al. "Protostellar collapse: the conditions to form dust-rich protoplanetary disks",
 * A&A, 2020.
 */
struct AnalyticalFormula_collapse : public AnalyticalFormula_base_hydro
{
    // Dimensionless attributes
    const int ndim;
    real_t four_pi_G;        
    real_t rho_fac;          // rho_outside = rho_in * rho_fac   
    real_t gamma0;           // Adiabatic index, adiabatic index
    real_t alpha;            // Thermal to gravitational energy ratio
    real_t beta;             // Rotational to gravitational energy ratio
    real_t delta_rho;        // Perturbation for fragmentation
    real_t omega;            // Solid body rotation
    real_t xmid, ymid, zmid; // Middle of the box

    // Attributes with dimensions (code units)
    real_t Cs0;     // Isothermal sound speed
    real_t rho_ad;  // Adiabatic density
    real_t M0;      // Total mass inside the collapse radius
    real_t R0;      // Radius of the box 

    AnalyticalFormula_collapse( ConfigMap& configMap ) :
        ndim( configMap.getValue<int>("mesh", "ndim", 3) ),
        four_pi_G(configMap.getValue<real_t>("gravity", "4_pi_G")),
        rho_fac( configMap.getValue<real_t>("collapse", "rho_fac", 1.0e-2)),
        gamma0(configMap.getValue<real_t>("hydro", "gamma0", 5.0/3.0)),
        alpha(configMap.getValue<real_t>("collapse", "alpha", 0.25)),
        beta(configMap.getValue<real_t>("collapse", "beta", 0.0)),
        delta_rho(configMap.getValue<real_t>("collapse", "delta_rho", 0.0))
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

        auto Cs0_unit    = configMap.getValue<Units::Velocity>("hydro", "Cs0");
        auto rho_ad_unit = configMap.getValue<Units::Density>("hydro", "rho_ad");
        auto R0_unit     = (alpha * 2.0 * Units::NEWTON_G() * M0_unit * mu_g*Mh) / (5.0 * kB*T0); 

        M0     = M0_unit.convert_to(Units::code_units().getUnit<Units::Mass>());
        R0     = R0_unit.convert_to(Units::code_units().getUnit<Units::Length>());
        Cs0    = Cs0_unit.convert_to(Units::code_units().getUnit<Units::Velocity>());
        rho_ad = rho_ad_unit.convert_to(Units::code_units().getUnit<Units::Density>());

        std::cout << "Collapse initialisation (in code units): " << std::endl;
        std::cout << "  - Mass   = " << M0 << std::endl;
        std::cout << "  - Radius = " << R0 << std::endl;
        std::cout << "  - Cs0    = " << Cs0 << std::endl;
        std::cout << "  - rho_ad = " << rho_ad << std::endl;
    }

    KOKKOS_INLINE_FUNCTION
    State value( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const
    {
        const real_t ddx = x-xmid;
        const real_t ddy = y-ymid;
        const real_t ddz = z-zmid;
        const real_t r = Kokkos::sqrt(ddx*ddx+ddy*ddy+ddz*ddz);

        real_t rho_in = 3.0*M0 / (four_pi_G * R0*R0*R0);
        const real_t rho_out = rho_in * rho_fac;

        const real_t omega = Kokkos::sqrt(beta*four_pi_G*rho_in);
        State res;
        res.rho = (r <= R0 ? rho_in : rho_out);
        const real_t p0 = alpha*rho_in*rho_in*R0*R0*2.0*four_pi_G/15.0;

        //const real_t p = res.rho * Cs0*Cs0*(1.0 + Kokkos::pow(res.rho/rho_ad, gamma0-1.0));

        real_t p, vx, vy, vz;
        if (r <= R0) {
            const real_t rr = Kokkos::sqrt(ddx*ddx+ddz*ddz);
            res.rho *= 1.0+delta_rho*Kokkos::cos(2.0*Kokkos::atan2(ddy,ddx)); // Taking theta_mag = 0.0 in the hydro case
            vx =  omega*ddy;
            vy = -omega*ddx;
            vz = 0.0;
            p = p0;
        }
        else {
            vx = 0.0;
            vy = 0.0;
            vz = 0.0;
            p = p0 * rho_fac;
        }
        res.rho_u = res.rho * vx;
        res.rho_v = res.rho * vy;
        res.rho_w = res.rho * vz;

        const real_t Ek = 0.5 * res.rho * (vx*vx+vy*vy+vz*vz);

        res.e_tot = Ek + p / (gamma0-1.0);


        return res;
    } 
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_collapse>, 
                "collapse");