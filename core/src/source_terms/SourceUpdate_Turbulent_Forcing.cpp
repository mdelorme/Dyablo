#include "SourceUpdate_base.h"

#include <Kokkos_Complex.hpp>
#include <Kokkos_Random.hpp>
#include <KokkosFFT.hpp>

using execution_space = Kokkos::DefaultExecutionSpace;
using complex_t = Kokkos::complex<real_t>;

namespace dyablo{


class SourceUpdate_Turbulent_Forcing : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  int ndim;
  // Size of the uniform grid for the FFT
  size_t grid_size;
  // Correlation time for the OU process
  real_t T_driv;

  real_t xmin, ymin, zmin;
  real_t xmax, ymax, zmax;

  // Force field in Fourier space
  Kokkos::View<complex_t****> force_field_k;
  Kokkos::View<complex_t****> wiener_process;

  // Random number generator
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool;

public:
  SourceUpdate_Turbulent_Forcing(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  : foreach_cell(foreach_cell),
    ndim(configMap.getValue<int>("mesh", "ndim", 3)),
    grid_size(configMap.getValue<size_t>("turbulent_forcing", "grid_size", 64)),
    T_driv(configMap.getValue<real_t>("turbulent_forcing", "T_driv", 1.0)),
    xmin(configMap.getValue<real_t>("mesh", "xmin", 0.0)),
    ymin(configMap.getValue<real_t>("mesh", "ymin", 0.0)),
    zmin(configMap.getValue<real_t>("mesh", "zmin", 0.0)),
    xmax(configMap.getValue<real_t>("mesh", "xmax", 1.0)),
    ymax(configMap.getValue<real_t>("mesh", "ymax", 1.0)),
    zmax(configMap.getValue<real_t>("mesh", "zmax", 1.0)),

    force_field_k([](int ndim, size_t grid_size) {
      size_t nkx, nky, nkz;
      if (ndim == 1) {
        nkx = grid_size / 2 + 1;
        nky = 1;
        nkz = 1;
      } else if (ndim == 2) {
        nkx = grid_size;
        nky = grid_size / 2 + 1;
        nkz = 1;
      } else { // ndim == 3
        nkx = grid_size;
        nky = grid_size;
        nkz = grid_size / 2 + 1;
      }

      return Kokkos::View<complex_t****>("force_field_k", ndim, nkx, nky, nkz);
    }(ndim, grid_size)),
    wiener_process("wiener_process", ndim, force_field_k.extent(1), force_field_k.extent(2), force_field_k.extent(3)),
    random_pool(configMap.getValue<uint64_t>("turbulent_forcing", "random_seed", 12345))
  { }

  template< int ndim >
  inline Kokkos::View<real_t****> ifft() {
    auto exec_space = execution_space();

    Kokkos::View<real_t****> force_field("force_field", ndim, grid_size, grid_size, grid_size);

    if constexpr (ndim == 1) {
      // Recast to 1D
      Kokkos::View<complex_t**> force_field_k_1D = Kokkos::subview(force_field_k, Kokkos::ALL(), Kokkos::ALL(), 0, 0);
      Kokkos::View<real_t**> force_field_1D = Kokkos::subview(force_field, Kokkos::ALL(), Kokkos::ALL(), 0, 0);

      // Do 1D FFT
      KokkosFFT::irfftn(exec_space, force_field_k_1D, force_field_1D, {-1});
    } else if constexpr (ndim == 2) {
      // Recast to 2D
      Kokkos::View<complex_t***> force_field_k_2D = Kokkos::subview(force_field_k, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL(), 0);
      Kokkos::View<real_t***> force_field_2D = Kokkos::subview(force_field, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL(), 0);

      // Do 2D FFT
      KokkosFFT::irfftn(exec_space, force_field_k_2D, force_field_2D, {-2, -1});
    } else if constexpr (ndim == 3) {
      // Only 3D FFT are supported
      for (auto idim = 1; idim < ndim; ++idim) {
        auto force_field_k_idim = Kokkos::subview(force_field_k, idim, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        auto force_field_idim = Kokkos::subview(force_field, idim, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        KokkosFFT::irfftn(exec_space, force_field_k_idim, force_field_idim, {-3, -2, -1});
      }
    }

    return force_field;
  }

  void update_wiener_process( const real_t dt ) {
    auto md_range = Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
      {0, 0, 0, 0},
      {force_field_k.extent(0), force_field_k.extent(1), force_field_k.extent(2), force_field_k.extent(3)}
    );

    auto& wiener_process = this->wiener_process;
    auto& random_pool = this->random_pool;

    real_t sqrt_dt = SQRT(dt);

    Kokkos::parallel_for("update_wiener_process", md_range, KOKKOS_LAMBDA
        (const int idim, const int i, const int j, const int k) {
              auto generator = random_pool.get_state();

            real_t z0 = generator.normal(0, sqrt_dt);
            real_t z1 = generator.normal(0, sqrt_dt);
            complex_t dw(z0, z1);

            // Eq. (5) in Federrath 2010
            wiener_process(idim, i, j, k) += dw;
        });
  }

  template< int ndim >
  void update_aux( UserData &U, ScalarSimulationData& scalar_data)
  {
    // TODO: convert T_driv to code units
    real_t T_driv = this->T_driv;
    real_t dt = scalar_data.get<real_t>("dt");
    real_t two_pi = 2 * M_PI;

    auto md_range = Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
      {0, 0, 0},
      {force_field_k.extent(1), force_field_k.extent(2), force_field_k.extent(3)}
    );

    // TODO: make parameter
    real_t xi = 0.5;

    auto& dW = this->wiener_process;
    int nkx = grid_size;
    int nky = grid_size;
    int nkz = grid_size;

    // Compute df_k = -f_k * dt / T_driv
    Kokkos::parallel_for("update_force_field", md_range, KOKKOS_LAMBDA(const int i, const int j, const int k) {
      // Compute k vector
      real_t kx = ((real_t)((i <= grid_size / 2) ? i : i - grid_size)) / grid_size;
      real_t ky = ((real_t)((j <= grid_size / 2) ? j : j - grid_size)) / grid_size;
      real_t kz = ((real_t)((k <= grid_size / 2) ? k : k - grid_size)) / grid_size;
      real_t kk[3] = {kx, ky, kz};

      real_t k_mag2 = SQR(kx) + SQR(ky) + SQR(kz);
      real_t k_mag = SQRT(k_mag2);

      // Eq. (2) in Brucy 2024
      bool mask = (k_mag >= 1 * two_pi) && (k_mag <= 3 * two_pi);
      real_t F0 = (1 - SQR(k_mag / two_pi - 2)) * mask;

      // Eq. (6) in Federrath 2010 (dotted with Wp)
      real_t PdW[3] = {0.0, 0.0, 0.0};

      for (auto idim = 0; idim < ndim; ++idim) {
        for (auto idim2 = 0; idim2 < ndim; ++idim2) {
          PdW[idim] += (
            xi * (idim == idim2) - (1 - 2 * xi) * kk[idim] * kk[idim2] / k_mag2
          ) * dW(idim2, i, j, k);
        }
      }

      // Eq. (1) in Brucy 2024
      for (auto idim = 0; idim < ndim; ++idim) {
        force_field_k(idim, i, j, k) += (
          -force_field_k(idim, i, j, k) * dt / T_driv + PdW[idim] * F0
        );
      }
    });

    // Use inverse FFT to obtain force field in real space
    const auto& force_field = this->ifft<ndim>();

    // Now, loop over all cells and add force to velocity field
    auto cells = foreach_cell.getCellMetaData();
    size_t grid_size = this->grid_size;
    real_t xmin = this->xmin;
    real_t ymin = this->ymin;
    real_t zmin = this->zmin;
    real_t xmax = this->xmax;
    real_t ymax = this->ymax;
    real_t zmax = this->zmax;

    foreach_cell.foreach_cell("add_turbulent_forcing", U.getShape(),
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell)
    {
      auto cell_pos = cells.getCellCenter(iCell);

      // Interpolate force from 2^ndim grid points
      real_t force[3] = {0.0, 0.0, 0.0};
      // Compute normalized position in [0,1]
      real_t x01 = (cell_pos[0]-xmin)/(xmax-xmin);
      real_t y01 = (cell_pos[1]-ymin)/(ymax-ymin);
      real_t z01 = (cell_pos[2]-zmin)/(zmax-zmin);
      // Compute position in grid
      real_t xg = x01 * grid_size - 0.5;
      real_t yg = y01 * grid_size - 0.5;
      real_t zg = z01 * grid_size - 0.5;
      int i0 = (int)floor(xg) % grid_size;
      int j0 = (int)floor(yg) % grid_size;
      int k0 = (int)floor(zg) % grid_size;
      int i1 = (i0 + 1) % grid_size;
      int j1 = (j0 + 1) % grid_size;
      int k1 = (k0 + 1) % grid_size;
      real_t dx = xg - i0;
      real_t dy = yg - j0;
      real_t dz = zg - k0;

      if constexpr (ndim == 1) {
        force[0] = (
          (1-dx) * force_field(0, i0, 0, 0) +
          dx     * force_field(0, i1, 0, 0)
        );
      } else if constexpr (ndim == 2) {
        for (auto idim = 0; idim < ndim; ++idim) {
          force[idim] = (
            (1-dx)*(1-dy) * force_field(idim, i0, j0, 0) +
            (1-dx)*dy     * force_field(idim, i0, j1, 0) +
            dx*(1-dy)     * force_field(idim, i1, j0, 0) +
            dx*dy         * force_field(idim, i1, j1, 0)
          );
        }
      } else if constexpr (ndim == 3) {
        for (auto idim = 0; idim < ndim; ++idim) {
          force[idim] = (
            (1-dx)*(1-dy)*(1-dz) * force_field(idim, i0, j0, k0) +
            (1-dx)*(1-dy)*dz     * force_field(idim, i0, j0, k1) +
            (1-dx)*dy*(1-dz)     * force_field(idim, i0, j1, k0) +
            (1-dx)*dy*dz         * force_field(idim, i0, j1, k1) +
            dx*(1-dy)*(1-dz)     * force_field(idim, i1, j0, k0) +
            dx*(1-dy)*dz         * force_field(idim, i1, j0, k1) +
            dx*dy*(1-dz)         * force_field(idim, i1, j1, k0) +
            dx*dy*dz             * force_field(idim, i1, j1, k1)
          );
        }
      }
    });
  }

  void update( UserData &U, ScalarSimulationData& scalar_data) {
    if (ndim == 1) {
      update_aux<1>(U, scalar_data);
    } else if (ndim == 2) {
      update_aux<2>(U, scalar_data);
    } else if (ndim == 3) {
      update_aux<3>(U, scalar_data);
    }
  }
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory,
                  dyablo::SourceUpdate_Turbulent_Forcing,
                  "SourceUpdate_Turbulent_Forcing" );