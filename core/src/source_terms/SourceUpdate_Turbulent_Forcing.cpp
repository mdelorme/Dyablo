#include "SourceUpdate_base.h"

#include <Kokkos_Complex.hpp>
#include <Kokkos_Random.hpp>
#include <KokkosFFT.hpp>

using execution_space = Kokkos::DefaultExecutionSpace;
template <typename T> using View2D = Kokkos::View<T**, execution_space>;

namespace dyablo{
/**
 * @brief Photons source term for a single photons beam
 */
class SourceUpdate_Turbulent_Forcing : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;

public:
  SourceUpdate_Turbulent_Forcing(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  :  foreach_cell(foreach_cell)
  { }

  void update( UserData &U, ScalarSimulationData& scalar_data)
  {
    // Convert force field to uniform 2D array
    constexpr int n0 = 4, n1 = 8;

    View2D<Kokkos::complex<double> > x_hat("x_hat", n0, n1/2+1);
    // Use unmanaged view to do in-place FFT
    View2D<double> x(reinterpret_cast<double*>(x_hat.data()), n0, n1);

    Kokkos::Random_XorShift64_Pool<> random_pool(12345);
    Kokkos::fill_random(x, random_pool, 1);
    Kokkos::fence();

    // FFT along -1 axis and batched along 0th axis
    KokkosFFT::axis_type<2> axes = {-2, -1};
    KokkosFFT::Plan rfft2_plan(execution_space(), x, x_hat,
                               KokkosFFT::Direction::forward, axes);
    KokkosFFT::Plan irfft2_plan(execution_space(), x_hat, x,
                                KokkosFFT::Direction::backward, axes);

    KokkosFFT::execute(rfft2_plan, x, x_hat);
    KokkosFFT::execute(irfft2_plan, x_hat, x);
  }
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Turbulent_Forcing, 
                  "SourceUpdate_Turbulent_Forcing" );