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
  real_t T_corr;

  real_t xmin, ymin, zmin;
  real_t xmax, ymax, zmax;

  // Force field in real space
  Kokkos::View<real_t****> force_field;
  // Force field in Fourier space
  Kokkos::View<complex_t****> force_field_k;

public:
  SourceUpdate_Turbulent_Forcing(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  : foreach_cell(foreach_cell),
    ndim(configMap.getValue<int>("mesh", "ndim", 3)),
    grid_size(configMap.getValue<size_t>("turbulent_forcing", "grid_size", 64)),
    T_corr(configMap.getValue<real_t>("turbulent_forcing", "T_corr", 1.0)),
    xmin(configMap.getValue<real_t>("mesh", "xmin", 0.0)),
    ymin(configMap.getValue<real_t>("mesh", "ymin", 0.0)),
    zmin(configMap.getValue<real_t>("mesh", "zmin", 0.0)),
    xmax(configMap.getValue<real_t>("mesh", "xmax", 1.0)),
    ymax(configMap.getValue<real_t>("mesh", "ymax", 1.0)),
    zmax(configMap.getValue<real_t>("mesh", "zmax", 1.0)),

    force_field("force_field", ndim, grid_size, grid_size, grid_size),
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
    }(ndim, grid_size))
  { }

  template< int ndim >
  inline void ifft() {
    auto exec_space = execution_space();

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
  }

  template< int ndim >
  void update_aux( UserData &U, ScalarSimulationData& scalar_data)
  {
    // TODO: convert T_corr to code units
    real_t T_corr = this->T_corr;
    real_t dt = scalar_data.get<real_t>("dt");

    auto md_range = Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
      {0, 0, 0, 0},
      {force_field_k.extent(0), force_field_k.extent(1), force_field_k.extent(2), force_field_k.extent(3)}
    );

    // Compute df_k = -f_k * dt / T_corr
    Kokkos::parallel_for("update_force_field", md_range, KOKKOS_LAMBDA
        (const int idim, const int i, const int j, const int k) {
            force_field_k(idim, i, j, k) -= force_field_k(idim, i, j, k) * dt / T_corr;
        });

    // Use inverse FFT to obtain force field in real space
    ifft<ndim>();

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