#include "SourceUpdate_base.h"

#include "../hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "foreach_cell/ForeachCell_utils.h"

namespace dyablo{

/**
 * @brief Calculating h_i as in Schmidt 2009
 * 
 * h_1 and h_2 are structural terms used for refinements. We compute them as in 
 * Schmidt et al 2009, "Numerical simulations of compressively driven interstellar turbulence: I. Isothermal gas",
 * A&A 
 */
class SourceUpdate_Schmidt_h_terms : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  Timers& timers;

  real_t temperature_conv_factor;
public:
  SourceUpdate_Schmidt_h_terms(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  :  foreach_cell(foreach_cell),
     timers(timers)
  { }

  ~SourceUpdate_Schmidt_h_terms() {}

  template<int ndim>
  void update_aux( UserData &U,
                   ScalarSimulationData &scalar_data,
                   real_t dt) {
    using CellIndex = typename ForeachCell::CellIndex;

    ForeachCell& foreach_cell = this->foreach_cell;

    timers.get("Source Schmidt H terms").start();
                    
    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();
    Kokkos::fence();

    using FieldAccessor = UserData::FieldAccessor;

    enum VarIndexIn {IRHO, IRHO_U, IRHO_V, IRHO_W};
    std::vector<FieldAccessor::FieldInfo> fields_info_Uin {{"rho",    IRHO},
                                                           {"rho_vx", IRHO_U},
                                                           {"rho_vy", IRHO_V}};
    if (ndim == 3)
      fields_info_Uin.push_back({"rho_vz", IRHO_W});

    FieldAccessor Uin = U.getAccessor(fields_info_Uin);

    enum VarIndexOut {IH1, IVORT};
    FieldAccessor Uout = U.getAccessor({{"h1", IH1},
                                        {"vorticity", IVORT}});

    // 1. Calculating h1 and reducing sum_h1
    real_t local_sum_h1   = 0.0;
    real_t inv_ncells = 1.0 / foreach_cell.getNumCells_global();
    const auto& lmesh = cellmetadata.getLightOctree();
    
    foreach_cell.reduce_cell( "Schmidt::Calculating_h", Uout.getShape(), 
      KOKKOS_LAMBDA(const CellIndex& iCell, real_t &tmp_sum_h1) {
        ForeachCell::SearchMode_neighbor search_neighbor_origin( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::ORIGIN );
          
        auto get_neighbor_val = [&](VarIndexIn var_in, ComponentIndex3D dir, int offset) -> real_t {
          ForeachCell::CellIndex::offset_t off{};
          off[dir] = offset;
          auto iCell_n = iCell.getNeighbor(off, search_neighbor_origin);
          int level_diff = iCell_n.level_diff();
          real_t vel_comp = 0.0;

          if (level_diff < 0) {
            int subcell_count = 
            foreach_sibling_scattered(ndim, iCell_n, lmesh,
              [&](const CellIndex& iCell_neigh) {
                real_t small_vel_comp = Uin.at(iCell_neigh, var_in) / Uin.at(iCell_neigh, IRHO); 
                vel_comp += small_vel_comp;
              });
            vel_comp /= subcell_count;
          }
          else
            vel_comp = Uin.at(iCell_n, var_in) / Uin.at(iCell_n, IRHO);
          return vel_comp;
        };

        auto get_gradient = [&](VarIndexIn var_in, ComponentIndex3D dir) -> real_t {
          real_t val_p = get_neighbor_val(var_in, dir, 1);
          real_t val_m = get_neighbor_val(var_in, dir, -1);
          /** 
           * @todo Might be good to calculate the correct distances between the cells
           **/
          const real_t dh = cellmetadata.getCellSize(iCell)[dir];
          return (val_p - val_m) / (2.0 * dh);
        };

        real_t vort_x = (ndim == 2 ? 0.0 : get_gradient(IRHO_W, IY) - get_gradient(IRHO_V, IZ));
        real_t vort_y = (ndim == 2 ? 0.0 : get_gradient(IRHO_U, IZ) - get_gradient(IRHO_W, IX));
        real_t vort_z = get_gradient(IRHO_V, IX) - get_gradient(IRHO_U, IY);
        
        real_t vort2 = vort_x*vort_x + vort_y*vort_y + vort_z*vort_z;
        
        Uout.at(iCell, IVORT) = Kokkos::sqrt(vort2);
        Uout.at(iCell, IH1) = 0.5 * vort2;

        tmp_sum_h1 += 0.5 * vort2;
      }, Kokkos::Sum<real_t>(local_sum_h1));

    // 2. Summing all sum_h1 over MPI processes
    real_t sum_h1;
    auto communicator = foreach_cell.get_amr_mesh().getMpiComm();
    communicator.MPI_Allreduce(&local_sum_h1, &sum_h1, 1, MpiComm::MPI_Op_t::SUM);
    
    // 3. Calculating avg_h1 and storing
    real_t avg_h1 = sum_h1 * inv_ncells;
    scalar_data.set<real_t>("avg_h1", avg_h1);

    // 4. Reducing sum_std_h1
    Kokkos::fence();
    real_t local_sum_std_h1 = 0.0;
    foreach_cell.reduce_cell( "Schmidt::Calculating_std_h", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell, real_t &tmp_sum_std_h1) {
        real_t h1 = Uout.at(iCell, IH1);
        
        tmp_sum_std_h1 += (h1-avg_h1)*(h1-avg_h1);
      }, Kokkos::Sum<real_t>(local_sum_std_h1));

    // 5. Summing all sum_std_h1 over MPI processes
    real_t sum_std_h1;
    communicator.MPI_Allreduce(&local_sum_std_h1, &sum_std_h1, 1, MpiComm::MPI_Op_t::SUM);

    // 6. Calculating std_h1 and storing 
    real_t std_h1 = Kokkos::sqrt(sum_std_h1 * inv_ncells);
    scalar_data.set<real_t>("std_h1", std_h1);
    timers.get("Source Schmidt H terms").stop();
  }

  void update( UserData &U,
               ScalarSimulationData& scalar_data)
  {
    uint32_t ndim = foreach_cell.getDim();
    real_t dt = scalar_data.get<real_t>("dt");
    if (ndim == 2)
      update_aux<2>(U, scalar_data, dt);
    else
      update_aux<3>(U, scalar_data, dt);
  }
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Schmidt_h_terms, 
                  "SourceUpdate_Schmidt_h_terms" );