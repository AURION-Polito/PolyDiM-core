// _LICENSE_HEADER_
//
// Copyright (C) 2019 - 2025.
// Terms register on the GPL-3.0 license.
//
// This file can be redistributed and/or modified under the license terms.
//
// See top level LICENSE file for more details.
//
// This file can be used citing references in CITATION.cff file.

#include "assembler_PCC_2D_functions.hpp"
#include "EllipticEquation.hpp"
#include "assembler_PCC_2D_functions_utilities.hpp"
#include <cassert>
#include "Eigen_LUSolver.hpp"

namespace Polydim
{
  namespace PDETools
  {
    namespace Assembler_Utilities
    {
      namespace PCC_2D
      {
        // ***************************************************************************
        Polydim::PDETools::Assembler_Utilities::PCC_2D::Post_Process_Data_APosterioriError compute_elliptic_a_posteriori_error(
            const Gedim::GeometryUtilities &geometry_utilities,
            const Gedim::MeshMatricesDAO &mesh,
            const Gedim::MeshUtilities::MeshGeometricData2D &mesh_geometric_data,
            const DOFs::DOFsManager::MeshDOFsInfo &trial_mesh_dofs_info,
            const Polydim::PDETools::DOFs::DOFsManager::DOFsData &trial_dofs_data,
            const Polydim::PDETools::LocalSpace_PCC_2D::ReferenceElement_Data &trial_reference_element_data,
            const std::function<double(const double&, const double&, const double&)>& diffusion_term_function,
            const std::function<std::array<double, 3>(const double &, const double &, const double &)> &advection_term_function,
            const std::function<double(const double &, const double &, const double &)> &reaction_term_function,
            const std::function<double(const double &, const double &, const double &)> &source_term_function,
            const std::function<double(const unsigned int, const double &, const double &, const double &)> &weak_term_function,
            const Eigen::VectorXd &numerical_solution,
            const Eigen::VectorXd &numerical_solution_strong)
        {
          Post_Process_Data_APosterioriError result;

          const auto num_solution = to_Eigen_Array(numerical_solution);
          const auto num_solution_strong = to_Eigen_Array(numerical_solution_strong);

          result.cell1Ds_flux_estimator.resize(mesh.Cell1DTotalNumber());
          result.cell2Ds_estimator.setZero(mesh.Cell2DTotalNumber());
          result.cell2Ds_flux_estimator.setZero(mesh.Cell2DTotalNumber());
          result.cell2Ds_residual_estimator.setZero(mesh.Cell2DTotalNumber());
          result.estimator = 0.0;

          for (unsigned int c = 0; c < mesh.Cell2DTotalNumber(); c++)
          {
            if (!mesh.Cell2DIsActive(c))
              continue;

            const auto trial_local_space_data =
                Polydim::PDETools::LocalSpace_PCC_2D::CreateLocalSpace(geometry_utilities.Tolerance1D(),
                                                                       geometry_utilities.Tolerance2D(),
                                                                       mesh_geometric_data,
                                                                       c,
                                                                       trial_reference_element_data);

            const auto trial_basis_functions_values =
                Polydim::PDETools::LocalSpace_PCC_2D::BasisFunctionsValues(trial_reference_element_data,
                                                                           trial_local_space_data,
                                                                           Polydim::VEM::PCC::ProjectionTypes::Pi0k);
            const auto trial_basis_functions_derivative_values =
                Polydim::PDETools::LocalSpace_PCC_2D::BasisFunctionsDerivativeValues(trial_reference_element_data,
                                                                                     trial_local_space_data);

            const auto trial_basis_functions_laplacian_values =
                Polydim::PDETools::LocalSpace_PCC_2D::BasisFunctionsLaplacianValues(trial_reference_element_data,
                                                                                    trial_local_space_data);

            const auto cell2D_internal_quadrature =
                Polydim::PDETools::LocalSpace_PCC_2D::InternalQuadrature(trial_reference_element_data, trial_local_space_data);

            const auto local_count_dofs = Polydim::PDETools::Assembler_Utilities::local_count_dofs<2>(c, trial_dofs_data);
            const Eigen::VectorXd dofs_values =
                PDETools::Assembler_Utilities::global_solution_to_local_solution<2>(c,
                                                                                    trial_dofs_data,
                                                                                    local_count_dofs.num_total_dofs,
                                                                                    local_count_dofs.offsets_DOFs,
                                                                                    {0},
                                                                                    {0},
                                                                                    num_solution,
                                                                                    num_solution_strong);

            const Eigen::VectorXd u_on_quadrature = trial_basis_functions_values * dofs_values;
            std::array<Eigen::VectorXd, 2> u_gradient_on_quadrature;
            u_gradient_on_quadrature.at(0) = trial_basis_functions_derivative_values.at(0) * dofs_values;
            u_gradient_on_quadrature.at(1) = trial_basis_functions_derivative_values.at(1) * dofs_values;
            const Eigen::VectorXd u_laplacian_on_quadrature = trial_basis_functions_laplacian_values *
                                                              dofs_values;

            double epsilon = 0.0;
            double beta = 0.0;
            const double& cell2D_diameter = mesh_geometric_data.Cell2DsDiameters.at(c);
            Eigen::VectorXd local_residual_estimator = Eigen::VectorXd::Zero(u_on_quadrature.size());

            if (diffusion_term_function)
            {
              const auto diffusion_term_values =
                  function_evaluation(cell2D_internal_quadrature.Points, diffusion_term_function);

              epsilon = diffusion_term_values.maxCoeff();
              local_residual_estimator.array() -= diffusion_term_values.array() *
                                                  u_laplacian_on_quadrature.array();
            }

            if (advection_term_function)
            {
              const auto advection_term_values =
                  function_evaluation(cell2D_internal_quadrature.Points, advection_term_function);

              beta -= 0.5 * (advection_term_values.at(0).maxCoeff() +
                             advection_term_values.at(1).maxCoeff());

              local_residual_estimator.array() +=
                  (advection_term_values.at(0).array() * u_gradient_on_quadrature.at(0).array() +
                   advection_term_values.at(1).array() * u_gradient_on_quadrature.at(1).array());
            }

            if (reaction_term_function)
            {
              const auto reaction_term_values =
                  function_evaluation(cell2D_internal_quadrature.Points, reaction_term_function);

              beta += reaction_term_values.maxCoeff();

              local_residual_estimator.array() += reaction_term_values.array() *
                                                  u_on_quadrature.array();
            }

            if (source_term_function)
            {
              const auto source_term_values =
                  function_evaluation(cell2D_internal_quadrature.Points, source_term_function);

              local_residual_estimator -= source_term_values;
            }

            double alpha = 0.0;
            if (epsilon == 0.0 && beta == 0.0)
              alpha = 1.0;
            else if (epsilon == 0.0)
              alpha = 1.0 / std::sqrt(beta);
            else if (beta == 0.0)
              alpha = cell2D_diameter / std::sqrt(epsilon);
            else
              alpha = std::min(cell2D_diameter / std::sqrt(epsilon),
                               1.0 / std::sqrt(beta));

            result.cell2Ds_residual_estimator[c] += alpha * alpha *
                                                    (cell2D_internal_quadrature.Weights.array() *
                                                     local_residual_estimator.array().square()).sum();
          }

          if (diffusion_term_function)
          {
            const auto flux_reference_quadrature =
                Gedim::Quadrature::Quadrature_Gauss1D::FillPointsAndWeights(2 *
                                                                            trial_reference_element_data.Order);
            const Eigen::VectorXd flux_curvilinear_coordinates = flux_reference_quadrature.Points.row(0);
            const unsigned int num_reference_quadrature_points = flux_reference_quadrature.Points.cols();


            for (unsigned int cell1D_index = 0; cell1D_index < mesh.Cell1DTotalNumber(); cell1D_index++)
            {
              if (!mesh.Cell1DIsActive(cell1D_index))
                continue;

              const auto &boundary_info = trial_mesh_dofs_info.CellsBoundaryInfo.at(1).at(cell1D_index);

              switch (boundary_info.Type)
              {
                case Polydim::PDETools::DOFs::DOFsManager::MeshDOFsInfo::BoundaryInfo::BoundaryTypes::Weak:
                case Polydim::PDETools::DOFs::DOFsManager::MeshDOFsInfo::BoundaryInfo::BoundaryTypes::None:
                  break;
                case Polydim::PDETools::DOFs::DOFsManager::MeshDOFsInfo::BoundaryInfo::BoundaryTypes::Strong:
                  continue;
                default:
                  throw std::runtime_error("Boundary type not managed");
              }

              result.cell1Ds_flux_estimator.at(cell1D_index).setZero(num_reference_quadrature_points);

              for (unsigned int n = 0; n < mesh.Cell1DNumberNeighbourCell2D(cell1D_index); ++n)
              {
                if (!mesh.Cell1DHasNeighbourCell2D(cell1D_index, n))
                  continue;

                const unsigned int cell2D_index = mesh.Cell1DNeighbourCell2D(cell1D_index, n);
                const unsigned int ed = mesh.Cell2DFindEdge(cell2D_index, cell1D_index);

                const unsigned int num_vertices = mesh_geometric_data.Cell2DsVertices.at(cell2D_index).cols();
                const auto trial_local_space_data =
                    Polydim::PDETools::LocalSpace_PCC_2D::CreateLocalSpace(geometry_utilities.Tolerance1D(),
                                                                           geometry_utilities.Tolerance2D(),
                                                                           mesh_geometric_data,
                                                                           cell2D_index,
                                                                           trial_reference_element_data);

                const auto local_count_dofs = Polydim::PDETools::Assembler_Utilities::local_count_dofs<2>(cell2D_index,
                                                                                                          trial_dofs_data);
                const Eigen::VectorXd dofs_values =
                    PDETools::Assembler_Utilities::global_solution_to_local_solution<2>(cell2D_index,
                                                                                        trial_dofs_data,
                                                                                        local_count_dofs.num_total_dofs,
                                                                                        local_count_dofs.offsets_DOFs,
                                                                                        {0},
                                                                                        {0},
                                                                                        num_solution,
                                                                                        num_solution_strong);

                const double edge_length = mesh_geometric_data.Cell2DsEdgeLengths.at(cell2D_index)[ed];
                const Eigen::Vector3d edge_origin = mesh_geometric_data.Cell2DsEdgeDirections.at(cell2D_index).at(ed)
                                                    ? mesh_geometric_data.Cell2DsVertices.at(cell2D_index).col(ed)
                                                    : mesh_geometric_data.Cell2DsVertices.at(cell2D_index).col((ed + 1) % num_vertices);
                const Eigen::Vector3d edge_tangent = mesh_geometric_data.Cell2DsEdgeTangents.at(cell2D_index).col(ed);
                const Eigen::Vector3d edge_normal = mesh_geometric_data.Cell2DsEdgeNormals.at(cell2D_index).col(ed);
                const double direction = mesh_geometric_data.Cell2DsEdgeDirections.at(cell2D_index)[ed] ? 1.0 : -1.0;


                Eigen::MatrixXd flux_quadrature_points(3, num_reference_quadrature_points);
                for (unsigned int q = 0; q < num_reference_quadrature_points; q++)
                  flux_quadrature_points.col(q) = edge_origin + direction * flux_curvilinear_coordinates[q] * edge_tangent;

                Eigen::VectorXd neumann_flux_values = Eigen::VectorXd::Zero(num_reference_quadrature_points);
                if (boundary_info.Type == Polydim::PDETools::DOFs::DOFsManager::MeshDOFsInfo::BoundaryInfo::BoundaryTypes::Weak &&
                    weak_term_function)
                {
                  neumann_flux_values = function_evaluation(boundary_info.Marker,
                                                            flux_quadrature_points,
                                                            weak_term_function);
                }

                const auto trial_basis_functions_derivative_flux_values =
                    Polydim::PDETools::LocalSpace_PCC_2D::BasisFunctionsDerivativeValues(trial_reference_element_data,
                                                                                         trial_local_space_data,
                                                                                         flux_quadrature_points);

                std::array<Eigen::VectorXd, 2> u_gradient_on_flux_quadrature;
                u_gradient_on_flux_quadrature.at(0) = trial_basis_functions_derivative_flux_values.at(0) * dofs_values;
                u_gradient_on_flux_quadrature.at(1) = trial_basis_functions_derivative_flux_values.at(1) * dofs_values;

                const auto diffusion_term_flux_values =
                    function_evaluation(flux_quadrature_points,
                                        diffusion_term_function);
                const double epsilon = diffusion_term_flux_values.maxCoeff();

                const Eigen::VectorXd flux_values = diffusion_term_flux_values.array() *
                                                    (edge_normal[0] * u_gradient_on_flux_quadrature.at(0) +
                                                    edge_normal[1] * u_gradient_on_flux_quadrature.at(1)).array();
                const Eigen::VectorXd local_flux_estimator = neumann_flux_values - flux_values;

                result.cell1Ds_flux_estimator.at(cell1D_index) += edge_length / epsilon *
                                                                  local_flux_estimator;

              }
            }

            for (unsigned int c = 0; c < mesh.Cell2DTotalNumber(); c++)
            {
              if (!mesh.Cell2DIsActive(c))
                continue;

              if (diffusion_term_function)
              {
                const unsigned int num_vertices = mesh_geometric_data.Cell2DsVertices.at(c).cols();
                for (unsigned int ed = 0; ed < num_vertices; ed++)
                {
                  const unsigned int cell1D_index = mesh.Cell2DEdge(c, ed);

                  const auto &boundary_info = trial_mesh_dofs_info.CellsBoundaryInfo.at(1).at(cell1D_index);

                  switch (boundary_info.Type) {
                    case Polydim::PDETools::DOFs::DOFsManager::MeshDOFsInfo::BoundaryInfo::BoundaryTypes::Weak:
                    case Polydim::PDETools::DOFs::DOFsManager::MeshDOFsInfo::BoundaryInfo::BoundaryTypes::None:
                      break;
                    case Polydim::PDETools::DOFs::DOFsManager::MeshDOFsInfo::BoundaryInfo::BoundaryTypes::Strong:
                      continue;
                    default:
                      throw std::runtime_error("Boundary type not managed");
                  }

                  const double edge_length = mesh_geometric_data.Cell2DsEdgeLengths.at(c)[ed];
                  const Eigen::MatrixXd flux_quadrature_weights = flux_reference_quadrature.Weights *
                                                                  std::abs(edge_length);

                  const auto& cell1D_flux_estimator = result.cell1Ds_flux_estimator.at(cell1D_index);
                  result.cell2Ds_flux_estimator[c] += (flux_quadrature_weights.array() *
                                                       cell1D_flux_estimator.array().square()).sum();
                }
              }
            }
          }

          for (unsigned int c = 0; c < mesh.Cell2DTotalNumber(); c++)
          {
            if (!mesh.Cell2DIsActive(c))
              continue;

            result.cell2Ds_estimator[c] = result.cell2Ds_residual_estimator[c] +
                                          result.cell2Ds_flux_estimator[c];
          }

          result.estimator = std::sqrt(result.cell2Ds_estimator.sum());

          return result;
        }
        // ***************************************************************************
        Polydim::PDETools::Assembler_Utilities::PCC_2D::Evaluate_Function_On_Cell2Ds_Data extract_solution_on_cell2Ds(
            const Gedim::GeometryUtilities &geometry_utilities,
            const Gedim::MeshMatricesDAO &mesh,
            const Gedim::MeshUtilities::MeshGeometricData2D &mesh_geometric_data,
            const Polydim::PDETools::LocalSpace_PCC_2D::ReferenceElement_Data &trial_reference_element_data,
            const std::function<double(const double &, const double &, const double &)> &evaluation_function)
        {
          Evaluate_Function_On_Cell2Ds_Data result;

          result.cell2Ds_values.setZero(mesh.Cell2DTotalNumber());

          if (evaluation_function)
          {

            for (unsigned int c = 0; c < mesh.Cell2DTotalNumber(); c++)
            {
              if (!mesh.Cell2DIsActive(c))
                continue;

              const auto trial_local_space_data =
                  Polydim::PDETools::LocalSpace_PCC_2D::CreateLocalSpace(geometry_utilities.Tolerance1D(),
                                                                         geometry_utilities.Tolerance2D(),
                                                                         mesh_geometric_data,
                                                                         c,
                                                                         trial_reference_element_data);

              const auto cell2D_internal_quadrature =
                  Polydim::PDETools::LocalSpace_PCC_2D::InternalQuadrature(trial_reference_element_data, trial_local_space_data);

              const double cell2D_area = cell2D_internal_quadrature.Weights.sum();
              if (geometry_utilities.IsValueZero(cell2D_area,
                                                 geometry_utilities.Tolerance2D()))
                continue;

              const Eigen::VectorXd f_on_quadrature = function_evaluation(cell2D_internal_quadrature.Points,
                                                                          evaluation_function);

              result.cell2Ds_values[c] = 1.0 / cell2D_area * (cell2D_internal_quadrature.Weights.array() *
                                                              f_on_quadrature.array()).sum();

            }
          }

          return result;
        }
        // ***************************************************************************
        Polydim::PDETools::Assembler_Utilities::PCC_2D::Evaluate_Function_On_Cell2Ds_Data project_function_from_dofs_to_cell2Ds(const Gedim::GeometryUtilities &geometry_utilities,
                                                                                                                                const Gedim::MeshMatricesDAO &mesh,
                                                                                                                                const Gedim::MeshUtilities::MeshGeometricData2D &mesh_geometric_data,
                                                                                                                                const Polydim::PDETools::DOFs::DOFsManager::DOFsData &trial_dofs_data,
                                                                                                                                const Polydim::PDETools::LocalSpace_PCC_2D::ReferenceElement_Data &trial_reference_element_data,
                                                                                                                                const Eigen::VectorXd &numerical_solution,
                                                                                                                                const Eigen::VectorXd &numerical_solution_strong)
        {
          Evaluate_Function_On_Cell2Ds_Data result;

          const auto num_solution = to_Eigen_Array(numerical_solution);
          const auto num_solution_strong = to_Eigen_Array(numerical_solution_strong);

          result.cell2Ds_values.setZero(mesh.Cell2DTotalNumber());

          for (unsigned int c = 0; c < mesh.Cell2DTotalNumber(); c++)
          {
            if (!mesh.Cell2DIsActive(c))
              continue;

            const auto trial_local_space_data =
                Polydim::PDETools::LocalSpace_PCC_2D::CreateLocalSpace(geometry_utilities.Tolerance1D(),
                                                                       geometry_utilities.Tolerance2D(),
                                                                       mesh_geometric_data,
                                                                       c,
                                                                       trial_reference_element_data);

            const auto trial_basis_functions_values =
                Polydim::PDETools::LocalSpace_PCC_2D::BasisFunctionsValues(trial_reference_element_data,
                                                                           trial_local_space_data,
                                                                           Polydim::VEM::PCC::ProjectionTypes::Pi0k);
            const auto cell2D_internal_quadrature =
                Polydim::PDETools::LocalSpace_PCC_2D::InternalQuadrature(trial_reference_element_data, trial_local_space_data);

            const auto local_count_dofs = Polydim::PDETools::Assembler_Utilities::local_count_dofs<2>(c, trial_dofs_data);
            const Eigen::VectorXd dofs_values =
                PDETools::Assembler_Utilities::global_solution_to_local_solution<2>(c,
                                                                                    trial_dofs_data,
                                                                                    local_count_dofs.num_total_dofs,
                                                                                    local_count_dofs.offsets_DOFs,
                                                                                    {0},
                                                                                    {0},
                                                                                    num_solution,
                                                                                    num_solution_strong);

            const double cell2D_area = cell2D_internal_quadrature.Weights.sum();

            if (geometry_utilities.IsValueZero(cell2D_area,
                                               geometry_utilities.Tolerance2D()))
              continue;

            const Eigen::VectorXd u_on_quadrature = trial_basis_functions_values * dofs_values;

            result.cell2Ds_values[c] = 1.0 / cell2D_area * (cell2D_internal_quadrature.Weights.array() *
                                                            u_on_quadrature.array()).sum();

          }

          return result;
        }
        // ***************************************************************************
        Polydim::PDETools::Assembler_Utilities::PCC_2D::Project_On_DOFs_Data compute_projector_from_cell2Ds_to_dofs(const Gedim::GeometryUtilities &geometry_utilities,
                                                                                                                    const Gedim::MeshMatricesDAO &mesh,
                                                                                                                    const Gedim::MeshUtilities::MeshGeometricData2D &mesh_geometric_data,
                                                                                                                    const Polydim::PDETools::DOFs::DOFsManager::DOFsData &trial_dofs_data,
                                                                                                                    const Polydim::PDETools::LocalSpace_PCC_2D::ReferenceElement_Data &trial_reference_element_data)
        {
          Project_On_DOFs_Data result;

          Gedim::Eigen_SparseArray<> mass_matrix;
          Gedim::Eigen_SparseArray<> mass_strong_matrix;
          mass_matrix.SetSize(trial_dofs_data.NumberDOFs,
                              trial_dofs_data.NumberDOFs);
          mass_strong_matrix.SetSize(trial_dofs_data.NumberDOFs,
                                     trial_dofs_data.NumberStrongs);

          Polydim::PDETools::Assembler_Utilities::local_matrix_to_global_matrix_dofs_data trial_local_matrix_to_global_matrix_dofs_data =
          {{std::cref(trial_dofs_data)}, {0}, {0}, {0}};

          Polydim::PDETools::Equations::EllipticEquation equation;
          for (unsigned int c = 0; c < mesh.Cell2DTotalNumber(); ++c)
          {
            if (!mesh.Cell2DIsActive(c))
              continue;

            const auto trial_local_space_data =
                Polydim::PDETools::LocalSpace_PCC_2D::CreateLocalSpace(geometry_utilities.Tolerance1D(),
                                                                       geometry_utilities.Tolerance2D(),
                                                                       mesh_geometric_data,
                                                                       c,
                                                                       trial_reference_element_data);

            const auto cell2D_internal_quadrature =
                Polydim::PDETools::LocalSpace_PCC_2D::InternalQuadrature(trial_reference_element_data,
                                                                         trial_local_space_data);

            const auto trial_basis_functions_values =
                Polydim::PDETools::LocalSpace_PCC_2D::BasisFunctionsValues(trial_reference_element_data,
                                                                           trial_local_space_data);

            const auto local_M = equation.ComputeCellReactionMatrix(Eigen::VectorXd::Ones(cell2D_internal_quadrature.Weights.size()),
                                                                    trial_basis_functions_values,
                                                                    trial_basis_functions_values,
                                                                    cell2D_internal_quadrature.Weights);

            Polydim::PDETools::Assembler_Utilities::assemble_local_matrix_to_global_matrix<2>(c,
                                                                                              trial_local_matrix_to_global_matrix_dofs_data,
                                                                                              trial_local_matrix_to_global_matrix_dofs_data,
                                                                                              local_M,
                                                                                              mass_matrix,
                                                                                              mass_strong_matrix);
          }

          mass_strong_matrix.Reset();
          mass_matrix.Create();
          result.full_projection = to_Sparse_Matrix_Data(mass_matrix);

          const auto& M = static_cast<const Eigen::SparseMatrix<double> &>(mass_matrix);
          result.mass_lumping_projection.setZero(trial_dofs_data.NumberDOFs);
          for (Eigen::Index k = 0; k < M.outerSize(); ++k)
          {
              for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it)
                  result.mass_lumping_projection[it.row()] += it.value();
          }

          return result;
        }
        // ***************************************************************************
        Polydim::PDETools::Assembler_Utilities::PCC_2D::Evaluate_Function_On_DOFs_Data project_function_from_cell2Ds_to_dofs(const Gedim::GeometryUtilities &geometry_utilities,
                                                                                                                             const Gedim::MeshMatricesDAO &mesh,
                                                                                                                             const Gedim::MeshUtilities::MeshGeometricData2D &mesh_geometric_data,
                                                                                                                             const Polydim::PDETools::DOFs::DOFsManager::DOFsData &trial_dofs_data,
                                                                                                                             const Polydim::PDETools::LocalSpace_PCC_2D::ReferenceElement_Data &trial_reference_element_data,
                                                                                                                             const Eigen::VectorXd &cell2Ds_values,
                                                                                                                             const Polydim::PDETools::Assembler_Utilities::PCC_2D::Project_On_DOFs_Data& projector,
                                                                                                                             const Project_On_DOFs_Data::DOFsProjectionTypes projection_type)
        {
          Evaluate_Function_On_DOFs_Data result;

          Gedim::Eigen_Array<> project_rhs;
          project_rhs.SetSize(trial_dofs_data.NumberDOFs);

          Polydim::PDETools::Assembler_Utilities::local_matrix_to_global_matrix_dofs_data trial_local_matrix_to_global_matrix_dofs_data =
          {{std::cref(trial_dofs_data)}, {0}, {0}, {0}};

          Polydim::PDETools::Equations::EllipticEquation equation;
          for (unsigned int c = 0; c < mesh.Cell2DTotalNumber(); ++c)
          {
            if (!mesh.Cell2DIsActive(c))
              continue;


            const auto trial_local_space_data =
                Polydim::PDETools::LocalSpace_PCC_2D::CreateLocalSpace(geometry_utilities.Tolerance1D(),
                                                                       geometry_utilities.Tolerance2D(),
                                                                       mesh_geometric_data,
                                                                       c,
                                                                       trial_reference_element_data);

            const auto cell2D_internal_quadrature =
                Polydim::PDETools::LocalSpace_PCC_2D::InternalQuadrature(trial_reference_element_data,
                                                                         trial_local_space_data);

            const auto trial_basis_functions_values =
                Polydim::PDETools::LocalSpace_PCC_2D::BasisFunctionsValues(trial_reference_element_data,
                                                                           trial_local_space_data,
                                                                           cell2D_internal_quadrature.Points);

            const Eigen::VectorXd cell2D_term_values = Eigen::VectorXd::Constant(cell2D_internal_quadrature.Weights.size(),
                                                                                 cell2Ds_values[c]);

            const auto local_rhs = equation.ComputeCellForcingTerm(cell2D_term_values,
                                                                   trial_basis_functions_values,
                                                                   cell2D_internal_quadrature.Weights);

            Polydim::PDETools::Assembler_Utilities::assemble_local_matrix_to_global_matrix<2>(c,
                                                                                              trial_local_matrix_to_global_matrix_dofs_data,
                                                                                              local_rhs,
                                                                                              project_rhs);
          }

          project_rhs.Create();

          result.function_strong.setZero(trial_dofs_data.NumberStrongs);

          switch (projection_type)
          {
            case Project_On_DOFs_Data::DOFsProjectionTypes::Full:
            {
              const auto P = PDETools::Assembler_Utilities::PCC_2D::to_Eigen_SparseArray(projector.full_projection);
              Gedim::Eigen_Array<> projection_result;
              projection_result.SetSize(trial_dofs_data.NumberDOFs);
              Gedim::Eigen_LUSolver solver;
              solver.Initialize(P);
              solver.Solve(project_rhs,
                           projection_result);

              result.function_dofs = PDETools::Assembler_Utilities::PCC_2D::to_VectorXd(projection_result);
            }
              break;
            case Project_On_DOFs_Data::DOFsProjectionTypes::MassLumping:
            {
              const auto& P_rhs = PDETools::Assembler_Utilities::PCC_2D::to_VectorXd(project_rhs);
              result.function_dofs = P_rhs.array() / projector.mass_lumping_projection.array();
            }
              break;
            default:
              throw std::runtime_error("Unknown projection type");
          }

          return result;
        }
        // ***************************************************************************
      } // namespace PCC_2D
    } // namespace Assembler_Utilities
  } // namespace PDETools
} // namespace Polydim
