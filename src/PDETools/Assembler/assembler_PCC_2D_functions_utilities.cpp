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

#include "assembler_PCC_2D_functions_utilities.hpp"

namespace Polydim
{
namespace PDETools
{
namespace Assembler_Utilities
{
namespace PCC_2D
{
// ***************************************************************************
std::list<Eigen::Triplet<double>> to_triplets(const Eigen::SparseMatrix<double> &M)
{
    std::list<Eigen::Triplet<double>> v;

    for (int i = 0; i < M.outerSize(); i++)
    {
        for (typename Eigen::SparseMatrix<double>::InnerIterator it(M, i); it; ++it)
        {
            if (it.value() != 0.0)
                v.push_back(Eigen::Triplet<double>(it.row(), it.col(), it.value()));
        }
    }

    return v;
}
// ***************************************************************************
Gedim::Eigen_SparseArray<> to_Eigen_SparseArray(const Sparse_Matrix_Data &A)
{
    Gedim::Eigen_SparseArray<> eigen_A;
    eigen_A.SetSize(A.size.at(0), A.size.at(1), Gedim::ISparseArray::SparseArrayTypes::None);

    eigen_A.Triplets(A.rows, A.cols, A.values);

    eigen_A.Create();

    return eigen_A;
}
// ***************************************************************************
Sparse_Matrix_Data to_Sparse_Matrix_Data(const Gedim::Eigen_SparseArray<> &A)
{
    Sparse_Matrix_Data result;

    const auto &eigen_A = static_cast<const Eigen::SparseMatrix<double> &>(A);
    const auto A_triplets = to_triplets(eigen_A);
    const auto num_triplets = A_triplets.size();

    result.size = {static_cast<unsigned int>(eigen_A.rows()), static_cast<unsigned int>(eigen_A.cols())};
    result.rows.resize(num_triplets);
    result.cols.resize(num_triplets);
    result.values.resize(num_triplets);

    unsigned int t = 0;
    for (const auto &triplet : A_triplets)
    {
        result.rows[t] = triplet.row();
        result.cols[t] = triplet.col();
        result.values[t] = triplet.value();
        t++;
    }

    return result;
}
// ***************************************************************************
Gedim::Eigen_SparseArray<> to_Eigen_SparseArray(const Sparse_Matrix_Data &A,
                                                const std::array<unsigned int, 2> &new_size,
                                                const std::array<unsigned int, 2> &shifts,
                                                const bool transpose)
{
    Gedim::Eigen_SparseArray<> eigen_A;
    eigen_A.SetSize(new_size.at(0), new_size.at(1), Gedim::ISparseArray::SparseArrayTypes::None);

    std::vector<unsigned int> shifted_rows(A.rows.size());
    std::vector<unsigned int> shifted_cols(A.cols.size());
    for (unsigned int t = 0; t < A.rows.size(); ++t)
    {
        shifted_rows.at(t) = A.rows.at(t) + shifts.at(0);
        shifted_cols.at(t) = A.cols.at(t) + shifts.at(1);
    }

    if (!transpose)
        eigen_A.Triplets(shifted_rows, shifted_cols, A.values);
    else
        eigen_A.Triplets(shifted_cols, shifted_rows, A.values);

    eigen_A.Create();

    return eigen_A;
}
// ***************************************************************************
Eigen::VectorXd function_evaluation(
    const Eigen::MatrixXd &points,
    const Eigen::VectorXd &u,
    const std::array<Eigen::VectorXd, 2> &u_gradient,
    const std::function<double(const double &, const double &, const double &, const double &, const std::array<double, 3> &)> &f)
{
  Eigen::VectorXd function_values(points.cols());

  for (int i = 0; i < points.cols(); ++i)
  {
    function_values[i] =
        f(points(0, i), points(1, i), points(2, i), u[i], std::array<double, 3>({u_gradient.at(0)[i], u_gradient.at(1)[i], 0.0}));
  }

  return function_values;
}
// ***************************************************************************
std::array<Eigen::VectorXd, 3> function_evaluation(
    const Eigen::MatrixXd &points,
    const Eigen::VectorXd &u,
    const std::array<Eigen::VectorXd, 2> &u_gradient,
    const std::function<std::array<double, 3>(const double &, const double &, const double &, const double &, const std::array<double, 3> &)> &f)
{
  std::array<Eigen::VectorXd, 3> function_values;
  function_values.at(0).resize(points.cols());
  function_values.at(1).resize(points.cols());
  function_values.at(2).resize(points.cols());

  for (int i = 0; i < points.cols(); ++i)
  {
    const auto result_f =
        f(points(0, i), points(1, i), points(2, i), u[i], std::array<double, 3>({u_gradient.at(0)[i], u_gradient.at(1)[i], 0.0}));

    function_values.at(0)[i] = result_f.at(0);
    function_values.at(1)[i] = result_f.at(1);
    function_values.at(2)[i] = result_f.at(2);
  }

  return function_values;
}
// ***************************************************************************
Eigen::VectorXd function_evaluation(const unsigned int marker,
                                    const Eigen::MatrixXd &points,
                                    const std::function<double(const unsigned int, const double &, const double &, const double &)> &f)
{
  Eigen::VectorXd function_values(points.cols());

  for (int i = 0; i < points.cols(); ++i)
  {
    function_values[i] = f(marker, points(0, i), points(1, i), points(2, i));
  }

  return function_values;
}
// ***************************************************************************
Eigen::VectorXd function_evaluation(const Eigen::MatrixXd &points,
                                    const std::function<double(const double &, const double &, const double &)> &f)
{
  Eigen::VectorXd function_values(points.cols());

  for (int i = 0; i < points.cols(); ++i)
  {
    function_values[i] = f(points(0, i), points(1, i), points(2, i));
  }

  return function_values;
}
// ***************************************************************************
std::array<Eigen::VectorXd, 3> function_evaluation(
    const Eigen::MatrixXd &points,
    const std::function<std::array<double, 3>(const double &, const double &, const double &)> &f)
{
  std::array<Eigen::VectorXd, 3> function_values;
  function_values.at(0).resize(points.cols());
  function_values.at(1).resize(points.cols());
  function_values.at(2).resize(points.cols());

  for (int i = 0; i < points.cols(); ++i)
  {
    const auto result_f = f(points(0, i), points(1, i), points(2, i));

    function_values.at(0)[i] = result_f.at(0);
    function_values.at(1)[i] = result_f.at(1);
    function_values.at(2)[i] = result_f.at(2);
  }

  return function_values;
}
// ***************************************************************************
std::array<Eigen::VectorXd, 9> function_evaluation(
    const Eigen::MatrixXd &points,
    const std::function<std::array<double, 9>(const double &, const double &, const double &)> &f)
{
  std::array<Eigen::VectorXd, 9> function_values;
  for (unsigned int d = 0; d < 9; ++d)
    function_values.at(d).resize(points.cols());

  for (int i = 0; i < points.cols(); ++i)
  {
    const auto result_f = f(points(0, i), points(1, i), points(2, i));

    for (unsigned int d = 0; d < 9; ++d)
      function_values.at(d)[i] = result_f.at(d);
  }

  return function_values;
}
// ***************************************************************************
Variational_Operator convert_operator(const Gedim::Eigen_SparseArray<> &elliptic_matrix, const Gedim::Eigen_SparseArray<> &elliptic_strong_matrix)
{
  Variational_Operator result;

  result.operator_dofs = to_Sparse_Matrix_Data(elliptic_matrix);
  result.operator_strong = to_Sparse_Matrix_Data(elliptic_strong_matrix);

  return result;
}
// ***************************************************************************
} // namespace PCC_2D
} // namespace Assembler_Utilities
} // namespace PDETools
} // namespace Polydim
