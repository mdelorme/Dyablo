#include "InitialConditions_base.h"

#include <hdf5.h>
#include <hdf5_hl.h>
#include <stdexcept>

#include "foreach_cell/ForeachCell.h"
#include "userdata_utils.h"
#include "user_data/FieldAccessor.h"
#include "user_data/ParticleAccessor.h"

#include "source_terms/SourceUpdate_Turbulent_Forcing.h"

namespace dyablo{

namespace{

template<typename T>
hid_t get_hdf5_type()
{
  static_assert( !std::is_same_v<T,T>, "get_hdf5_type not defined for this type" );
  return 0;
}
template<> [[maybe_unused]] hid_t get_hdf5_type<double>()    { return H5T_NATIVE_DOUBLE; }
template<> [[maybe_unused]] hid_t get_hdf5_type<uint32_t>()  { return H5T_NATIVE_UINT32; }
template<> [[maybe_unused]] hid_t get_hdf5_type<int32_t>()   { return H5T_NATIVE_INT32; }


class restart_file{
private:
  hid_t m_hdf5_file;

  hid_t get_group(const std::string& group_path)
  {
    std::stringstream ss (group_path);
    hid_t group_id = m_hdf5_file;
    std::string group_name;
    while( getline (ss, group_name, '/' ) )
    {
      hid_t group_id_old = group_id;
      htri_t group_exists = H5Lexists(group_id, group_name.c_str(), H5P_DEFAULT);
      if( group_exists <= 0 ) // Does not exist : create
        group_id = H5Gcreate(group_id, group_name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      else // Group exists
        group_id = H5Gopen(group_id, group_name.c_str(), H5P_DEFAULT);
      
      if( group_id_old != m_hdf5_file )
        H5Gclose(group_id_old);
    }
    return group_id;
  }

public:
  restart_file( const restart_file& ) = delete;

  restart_file(const std::string& filename)
  {
    hid_t plist = H5Pcreate(H5P_FILE_ACCESS);
#ifdef DYABLO_USE_MPI
    H5Pset_fapl_mpio(plist, MPI_COMM_WORLD, MPI_INFO_NULL);
#endif
    m_hdf5_file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, plist);
    H5Pclose(plist);
  }

  std::vector<std::string> list_fields( std::string hdf5_path )
  {
    std::vector<std::string> res;
    auto op_func = [](hid_t loc_id, const char *name, const H5L_info_t *info, void *operator_data)
    {
      std::vector<std::string>* res = static_cast<std::vector<std::string>*> (operator_data);
      res->push_back(name);
      return 0;
    };

    htri_t group_exists = H5Lexists(m_hdf5_file, hdf5_path.c_str(), H5P_DEFAULT);
    if( group_exists <= 0 ) // Group Does not exist : empty list
      return {};

    hid_t group_id = m_hdf5_file;
    if( hdf5_path!="" )
        group_id = H5Gopen(m_hdf5_file, hdf5_path.c_str(), H5P_DEFAULT);
    H5Literate(group_id, H5_INDEX_NAME, H5_ITER_NATIVE, NULL, op_func, &res);
    if(group_id != m_hdf5_file)
      H5Gclose( group_id );
    return res;
  }

  std::vector<hsize_t> get_field_layout( std::string hdf5_path )
  {
    hid_t dataset_properties = H5Pcreate(H5P_DATASET_ACCESS);
    hid_t dataset = H5Dopen2( m_hdf5_file, hdf5_path.c_str(), dataset_properties );
    hid_t filespace = H5Dget_space( dataset );
    int rank = H5Sget_simple_extent_ndims(filespace);
    std::vector<hsize_t> dims(rank);
    H5Sget_simple_extent_dims( filespace, dims.data(), nullptr );
    H5Dclose(dataset);
    H5Sclose(filespace);
    H5Pclose(dataset_properties);

    return dims;
  }

  template< typename T, int iOct_pos=T::rank-1  >
  void read_view_init( const std::string& name, T& view )
  {
    hid_t hdf5_type = get_hdf5_type<typename T::value_type>();
    constexpr hid_t rank = (hid_t)T::rank;

    hid_t dataset_properties = H5Pcreate(H5P_DATASET_ACCESS);
    hid_t dataset = H5Dopen2( m_hdf5_file, name.c_str(), dataset_properties );
    hid_t filespace = H5Dget_space( dataset );

    DYABLO_ASSERT_HOST_RELEASE( rank == H5Sget_simple_extent_ndims(filespace), "hdf5 error : dataset rank doesn't match view rank" );
    hsize_t dims[rank], maxdims[rank];
    H5Sget_simple_extent_dims( filespace, dims, maxdims );
    
    Kokkos::LayoutLeft layout_file{};
    for(int i=0; i<rank; i++)
        layout_file.dimension[rank-1-i] = dims[i];
    T view_file(name, layout_file);
    {
      hid_t read_properties = H5Pcreate(H5P_DATASET_XFER);
      #ifdef HDF5_IS_CUDA_AWARE      
        H5Dread( dataset, hdf5_type, filespace, filespace, read_properties, view_file.data() );      
      #else
        auto view_file_host = Kokkos::create_mirror_view( view_file );
        H5Dread( dataset, hdf5_type, filespace, filespace, read_properties, view_file_host.data() );
        Kokkos::deep_copy( view_file, view_file_host );
      #endif
      H5Pclose(read_properties);
    }
    userdata_utils::transpose_from_right_iOct<iOct_pos>(view_file, view);

    H5Dclose(dataset);
    H5Sclose(filespace);
    H5Pclose(dataset_properties);
  }

  // iOct should be outermost index
  template< typename T >
  void read_view( const std::string& name, const T& view )
  {
    hid_t hdf5_type = get_hdf5_type<typename T::value_type>();
    constexpr hid_t rank = (hid_t)T::rank;
    hsize_t local_dims[rank];
    hsize_t global_dims[rank];
    hsize_t local_start[rank];
    for( int i=1; i<rank; i++ )
    {
       local_dims[i] = view.extent(rank-1-i);
       global_dims[i] = view.extent(rank-1-i);
       local_start[i] = 0;
    }
    hid_t local_oct_count = view.extent(rank-1);
    hid_t global_oct_count;
    MPI_Allreduce( &local_oct_count, &global_oct_count, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD );
    // Perform exclusive prefix sum
    hid_t local_oct_start;
    MPI_Scan( &local_oct_count, &local_oct_start, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD );
    local_oct_start -= local_oct_count;
    local_dims[0] = local_oct_count;
    global_dims[0] = global_oct_count;
    local_start[0] = local_oct_start;

    hid_t filespace = H5Screate_simple( rank, global_dims, nullptr );
    hid_t  memspace = H5Screate_simple( rank,  local_dims, nullptr );

    // set some properties
    hid_t dataset_properties = H5Pcreate(H5P_DATASET_ACCESS);    

    hid_t dataset = H5Dopen2( m_hdf5_file, name.c_str(), dataset_properties );
    H5Sselect_hyperslab( filespace, H5S_SELECT_SET, local_start, nullptr, local_dims, nullptr );
    
    {
      hid_t read_properties = H5Pcreate(H5P_DATASET_XFER);
      #ifdef DYABLO_USE_MPI
        H5Pset_dxpl_mpio(read_properties, H5FD_MPIO_COLLECTIVE);
      #endif
      #ifdef HDF5_IS_CUDA_AWARE      
        H5Dread( dataset, hdf5_type, filespace, filespace, read_properties, view.data() );      
      #else
        auto view_host = Kokkos::create_mirror_view( view );
        H5Dread( dataset, hdf5_type, memspace, filespace, read_properties, view_host.data() );
        Kokkos::deep_copy( view, view_host );
      #endif
      H5Pclose(read_properties);
    }

    H5Dclose(dataset);
    H5Sclose(filespace);
    H5Sclose(memspace);
    H5Pclose(dataset_properties);
  }

  /**
   * @brief Reads a non-distributed view from the hdf5 file
   *
   * The view read here will be the same on all MPI processes
   *
   * @tparam View_t type of the view on device to be read
   * @param name path to the hdf5 dataset holding the data
   * @param view view to write to. The view should already be initialized with the correct extents
   */
  template< typename View_t >
  void read_sequential_view( const std::string& name, const View_t& view )
  {
    static_assert( std::is_same_v< typename View_t::array_layout, Kokkos::LayoutLeft >, "View is not LayoutLeft" );
   
    int view_rank = View_t::rank;
    std::vector<hsize_t> extents(view_rank);
    for (int i=0; i < view_rank; i++)
      extents[i] = view.extent(view_rank-1-i);

    hid_t type_id = get_hdf5_type<typename View_t::value_type>();

    hid_t memspace, filespace;
    {
      memspace = H5Screate_simple(view_rank, extents.data(), nullptr);
      filespace = H5Screate_simple(view_rank, extents.data(), nullptr);
    }

    // set some properties
    hid_t dataset_properties = H5Pcreate(H5P_DATASET_ACCESS);    

    hid_t dataset = H5Dopen2( m_hdf5_file, name.c_str(), dataset_properties );
    
    {
      hid_t read_properties = H5Pcreate(H5P_DATASET_XFER);
      #ifdef DYABLO_USE_MPI
        H5Pset_dxpl_mpio(read_properties, H5FD_MPIO_COLLECTIVE);
      #endif
      #ifdef HDF5_IS_CUDA_AWARE      
        H5Dread( dataset, hdf5_type, filespace, filespace, read_properties, view.data() );      
      #else
        auto view_host = Kokkos::create_mirror_view( view );
        H5Dread( dataset, type_id, memspace, filespace, read_properties, view_host.data() );
        Kokkos::deep_copy( view, view_host );
      #endif
      H5Pclose(read_properties);
    }

    H5Dclose(dataset);
    H5Sclose(filespace);
    H5Sclose(memspace);
    H5Pclose(dataset_properties);
  }

  /**
   * @brief Reads an attribute from the hdf5 file
   *
   * @tparam The type of the data to be read in the attribute
   * @param name the path to the attribute
   */
  template <typename T>
  T read_attribute(const std::string name) 
  {
    hid_t type_id = get_hdf5_type<T>();
    hid_t group_id;
    std::string varname;
    {
      auto slash_pos = name.find_last_of('/');
      
      std::string group_path;
      if( slash_pos != std::string::npos )
      {
        group_path = name.substr( 0, slash_pos );
        varname = name.substr( slash_pos+1 );
      }
      else
      {
        group_path = "";
        varname = name;
      }

      group_id = get_group(group_path);
    }

    hid_t attr = H5Aopen(group_id, varname.c_str(), H5P_DEFAULT);
    T result;
    herr_t status = H5Aread(attr, type_id, &result);
    if (status < 0) {
      std::ostringstream oss;
      oss << "Could not read attribute " << name << " from restart file";
      throw std::runtime_error(oss.str());
    }

    H5Aclose(attr);
    H5Gclose(group_id);
    return result;
  }


  ~restart_file()
  {
    if (m_hdf5_file) {
      H5Fclose(m_hdf5_file);
      m_hdf5_file = 0;
    }
  }
};

} // namspace


class InitialConditions_restart : public InitialConditions{
    struct Data{
        ForeachCell& foreach_cell;
        
        int level_min, level_max;

        // Turbulence restart
        int ndim;
        size_t grid_size;
        bool has_turbulence;
    } data;
    std::string filename;
    ForeachParticle foreach_particle;
public:
  InitialConditions_restart(
        ConfigMap& configMap, 
        ForeachCell& foreach_cell,  
        Timers& timers )
  : data({
      foreach_cell,
      foreach_cell.get_amr_mesh().get_level_min(),
      foreach_cell.get_amr_mesh().get_level_max(),
      configMap.getValue<int>("mesh", "ndim")
    }),
    filename( configMap.getValue<std::string>( "restart", "filename", "restart.h5" ) ),
    foreach_particle(foreach_cell.get_amr_mesh(), configMap)
  {
    auto sources = configMap.getValue<std::vector<std::string>>("source_terms", "updates", {});
    data.has_turbulence = false;
    for (auto &sid : sources) {
      if (sid == "SourceUpdate_Turbulent_Forcing") {
        data.has_turbulence = true;
        data.grid_size = configMap.getValue<size_t>("turbulent_forcing", "grid_size", 64);
      }
    }
  }

  void init( UserData& U )
  {
    ForeachCell& foreach_cell = data.foreach_cell;
    AMRmesh& pmesh     = foreach_cell.get_amr_mesh();

    uint32_t ndim = pmesh.getDim();
    int level_min = data.level_min;
    int level_max = data.level_max;

    restart_file restart_file(filename);

    // Initialize AMR tree
    {
        LightOctree_storage<>::oct_data_t lmesh_data;
        restart_file.read_view_init<decltype(lmesh_data),0>( "Octree", lmesh_data );

        uint32_t nbCells_local = lmesh_data.extent(0);
        uint32_t nbCells_ghost = 0;

        // TODO : find a better way to retrieve coarse_grid_size
        LightOctree_storage<> lmesh_storage( ndim, nbCells_local, nbCells_ghost, 0, 0, level_min, pmesh.get_coarse_grid_size() ); 

        Kokkos::deep_copy( lmesh_storage.getLocalSubview(), lmesh_data );

        // Read mesh from restart file
        Kokkos::Array<bool,3> periodic{false, false, false};
        LightOctree_hashmap input_lmesh( std::move(lmesh_storage), level_min, level_max, periodic );

        std::cout << "Restart mesh : " << input_lmesh.getNumOctants() << " octs." << std::endl;

        // Refine until level_max using analytical markers
        for (int level=level_min; level<level_max; ++level)
        {
            const LightOctree& lmesh = pmesh.getLightOctree();
            uint32_t nbOcts = lmesh.getNumOctants();

            Kokkos::View<bool*> markers( "InitialConditions_restart::markers", nbOcts );

            // TODO parallelize with Kokkos
            Kokkos::parallel_for( "InitialConditions_restart::mark_octs", nbOcts,
              KOKKOS_LAMBDA( uint32_t iOct_new )
            {
                LightOctree::pos_t pos = lmesh.getCenter({iOct_new, false});
                auto oct_size = lmesh.getSize({iOct_new, false});
                pos[IX] += oct_size[IX]*0.01; // Add epsilon to avoid hitting boundary
                pos[IY] += oct_size[IY]*0.01;
                if(ndim==3)
                  pos[IZ] += oct_size[IZ]*0.01;

                LightOctree::OctantIndex iOct_input = input_lmesh.getiOctFromPos( pos );
                int level_input = input_lmesh.getLevel(iOct_input);

                markers(iOct_new) = ( level_input > level );
            });

            // Copy computed markers to pmesh
            auto markers_host = Kokkos::create_mirror_view(markers);
            Kokkos::deep_copy( markers_host, markers );
            Kokkos::parallel_for( "InitialConditions_restart::copy_octants",
                Kokkos::RangePolicy<Kokkos::OpenMP>(Kokkos::OpenMP(), 0, nbOcts),
                [&](uint32_t iOct)
            {
                if( markers_host(iOct) )
                    pmesh.setMarker(iOct, 1);
            });

            // Refine the mesh according to markers
            pmesh.adapt();        
        }
    }

    // TODO distribute mesh initialization
    // Load balance once at the end
    pmesh.loadBalance();

    // Reallocate and fill U
    {
      U.reshape();
      auto fields = restart_file.list_fields("fields/");

      for( std::string field : fields )
      {
        U.new_fields({field});
        enum VarIndex_single { Ifield };
        UserData::FieldAccessor Ufield = U.getAccessor({{field, Ifield}});

        auto shape = Ufield.getShape();
        shape.nbGhosts = 0;
        ForeachCell::CellArray_global field_view(field + "_read", shape);
        
        restart_file.read_view( std::string("fields/") + field, field_view._U);        

        foreach_cell.foreach_cell( "restart_copy_field", U.getShape(),
          KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
        {
          Ufield.at( iCell, Ifield ) = field_view.at(iCell, 0);
        });
      }      
    }

    {     
      for( std::string particle_array : restart_file.list_fields("particles/") )
      {
        std::vector<hsize_t> field_dim = restart_file.get_field_layout(std::string("particles/")+particle_array+"/pos/x");

        DYABLO_ASSERT_HOST_RELEASE( field_dim.size() == 1, "Error while reading particles : hdf5 field particles/" << particle_array << "/pos/x is not a 1D array" );
        uint32_t nbParticles = field_dim[0];
        int mpi_rank = GlobalMpiSession::get_comm_world().MPI_Comm_rank();
        int nb_proc = GlobalMpiSession::get_comm_world().MPI_Comm_size();
        uint32_t nbParticles_local = (nbParticles*(mpi_rank+1))/nb_proc - (nbParticles*(mpi_rank))/nb_proc;

        U.new_ParticleArray(particle_array, nbParticles_local);
        const auto& P_pos = U.getParticleArray(particle_array);
        restart_file.read_view( std::string("particles/")+particle_array+"/pos/x", Kokkos::subview( P_pos.particle_position, Kokkos::ALL(), (int)IX ) );
        restart_file.read_view( std::string("particles/")+particle_array+"/pos/y", Kokkos::subview( P_pos.particle_position, Kokkos::ALL(), (int)IY ) );
        restart_file.read_view( std::string("particles/")+particle_array+"/pos/z", Kokkos::subview( P_pos.particle_position, Kokkos::ALL(), (int)IZ ) );

        ParticleData file_data( P_pos, 1 );

        for( std::string attr : restart_file.list_fields(std::string("particles/")+particle_array+"/attributes"))
        {
          restart_file.read_view( std::string("particles/")+particle_array+"/attributes/"+attr, Kokkos::subview( file_data.particle_data, Kokkos::ALL(), 0 ) );

          U.new_ParticleAttribute( particle_array, attr );
          enum VarIndex_attr{ Iattr };
          UserData::ParticleAccessor Pwrite = U.getParticleAccessor( particle_array, {{attr, Iattr}} );
          foreach_particle.foreach_particle( "restart_copy_pos", file_data,
            KOKKOS_LAMBDA(const ForeachParticle::ParticleIndex& iPart)
          {
            Pwrite.at( iPart, Iattr ) = file_data.at_ivar(iPart, 0);
          });          
        }
      }      
      
      U.distributeAllParticles();
    }

    // Turbulent forcing
    if (data.has_turbulence)
    {
      auto &force_field_singleton = ForceFieldSingleton::get_instance();
      force_field_singleton.active = true;
      // Creating the Kokkos views
      ForceFieldSingleton::init(data.ndim, data.grid_size);

      force_field_singleton.turbulence_norm = restart_file.read_attribute<real_t>("force_field/turbulence_norm");
      force_field_singleton.seed            = restart_file.read_attribute<int>("force_field/seed");

      // Reading from the hdf5 file
      std::string dir_names[3] {"X", "Y", "Z"};
      for (int idim=0; idim < data.ndim; ++idim) {
        ComponentIndex3D dir = static_cast<ComponentIndex3D>(idim);
        auto real_part = ForceFieldSingleton::create_real_view();
        auto imag_part = ForceFieldSingleton::create_real_view();
        restart_file.read_sequential_view("force_field/force_field_real_" + dir_names[idim], real_part);
        restart_file.read_sequential_view("force_field/force_field_imag_" + dir_names[idim], imag_part);
        ForceFieldSingleton::real_to_complex_view(dir, real_part, imag_part);
      }
    }
  }  
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, dyablo::InitialConditions_restart, "restart");