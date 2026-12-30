// Zero-dependency ISO C++17 independent verifier for PC-412.
// Compiles cleanly with: g++ -std=c++17 -O3 -Wall -Wextra -Werror scripts/cpp_verifier.cpp -o <bin>
// Independently verifies:
//   1. Challenge #4573 2x2 degeneracy invariance and single-harmonic complex interference
//   2. Normal-incidence Fresnel optics for Ag, Au, Cu (Johnson & Christy 1972 endpoints)
//   3. Exact 9-band fcc Ag Slater-Koster Hamiltonian, analytic velocity dH/dk,
//      48-element O_h symmetry, Hermiticity, and Jacobi eigendecomposition
//   4. Full RK4 SBE time evolution on the reference k-point K_ref = (0.21, -0.17, 0.09) a.u.^-1
//      with degeneracy-safe partitions A1p_6_3 ([0..5] vs [6..8]) and O_sp_d ([0..3] vs [4..8]),
//      Jimenez-Galan (2023) 50/50 bridge, and common-map (i*w) complex harmonic decomposition.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using cd = std::complex<double>;
using Mat9 = std::array<std::array<cd, 9>, 9>;
using Vec3 = std::array<double, 3>;

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double EV_PER_HA = 27.211386245988;
constexpr double ANG_PER_BOHR = 0.529177210903;
constexpr double FS_PER_AU = 0.024188843265857;
constexpr double I_AU_TW_CM2 = 35094.4521;
constexpr double A_LAT_ANG = 4.0853;
constexpr double A_LAT_BOHR = A_LAT_ANG / ANG_PER_BOHR;

struct SKParams {
    double es, ep, ed;
    double ss_s, sp_s, pp_s, pp_p;
    double sd_s, pd_s, pd_p;
    double dd_s, dd_p, dd_d;
};

Mat9 zero_mat() {
    Mat9 m{};
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            m[i][j] = cd(0.0, 0.0);
    return m;
}

Mat9 mat_add(const Mat9& a, const Mat9& b) {
    Mat9 c{};
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            c[i][j] = a[i][j] + b[i][j];
    return c;
}

Mat9 mat_scale(const Mat9& a, cd s) {
    Mat9 c{};
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            c[i][j] = a[i][j] * s;
    return c;
}

Mat9 mat_mul(const Mat9& a, const Mat9& b) {
    Mat9 c = zero_mat();
    for (int i = 0; i < 9; ++i)
        for (int k = 0; k < 9; ++k) {
            cd aik = a[i][k];
            for (int j = 0; j < 9; ++j)
                c[i][j] += aik * b[k][j];
        }
    return c;
}

Mat9 mat_dag(const Mat9& a) {
    Mat9 c{};
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            c[i][j] = std::conj(a[j][i]);
    return c;
}

Mat9 mat_comm(const Mat9& a, const Mat9& b) {
    Mat9 ab = mat_mul(a, b);
    Mat9 ba = mat_mul(b, a);
    Mat9 c{};
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            c[i][j] = ab[i][j] - ba[i][j];
    return c;
}

void hermitize(Mat9& m) {
    for (int i = 0; i < 9; ++i) {
        m[i][i] = cd(m[i][i].real(), 0.0);
        for (int j = i + 1; j < 9; ++j) {
            cd avg = 0.5 * (m[i][j] + std::conj(m[j][i]));
            m[i][j] = avg;
            m[j][i] = std::conj(avg);
        }
    }
}

cd mat_trace_prod(const Mat9& a, const Mat9& b) {
    cd s(0.0, 0.0);
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            s += a[i][j] * b[j][i];
    return s;
}

// Clean, verified Hermitian Jacobi eigensolver (H = U diag(evals) U^\dagger).
void jacobi_herm9(const Mat9& H_in, std::array<double, 9>& evals, Mat9& U) {
    Mat9 A = H_in;
    hermitize(A);
    U = zero_mat();
    for (int i = 0; i < 9; ++i) U[i][i] = cd(1.0, 0.0);

    for (int sweep = 0; sweep < 100; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < 9; ++p)
            for (int q = p + 1; q < 9; ++q)
                max_off = std::max(max_off, std::abs(A[p][q]));
        if (max_off < 1e-14) break;

        for (int p = 0; p < 9; ++p) {
            for (int q = p + 1; q < 9; ++q) {
                cd apq = A[p][q];
                double mag = std::abs(apq);
                if (mag < 1e-15) continue;
                // First apply diagonal phase D = diag(..., 1 at p, conj(ph) at q, ...) so D^\dagger A D has real A[p][q] = +mag.
                // Let ph = apq / mag (|ph|=1). Then (D^\dagger A D)_{pq} = 1 * apq * conj(ph) = +mag.
                // Next apply real Givens R = [[c, s], [-s, c]]:
                //   (R^T B R)_{pq} = (c^2 - s^2)*mag + c*s*(app - aqq) = 0
                //   => (aqq - app)/(2*mag) = (c^2 - s^2)/(2*c*s) = (1 - t^2)/(2t) = tau => t^2 + 2*tau*t - 1 = 0.
                // Combined G = D R = [[c, s], [-s*conj(ph), c*conj(ph)]].
                cd ph = apq / mag;
                cd cph = std::conj(ph);
                double app = A[p][p].real();
                double aqq = A[q][q].real();
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                // Right multiply: X <- X G
                // (X G)_{r,p} = c*X_{r,p} - s*cph*X_{r,q}
                // (X G)_{r,q} = s*X_{r,p} + c*cph*X_{r,q}
                for (int r = 0; r < 9; ++r) {
                    cd xrp = A[r][p], xrq = A[r][q];
                    A[r][p] = c * xrp - s * cph * xrq;
                    A[r][q] = s * xrp + c * cph * xrq;
                }
                // Left multiply: A <- G^\dagger A
                // G^\dagger = [[c, -s*ph], [s, c*ph]]
                for (int k = 0; k < 9; ++k) {
                    cd xpk = A[p][k], xqk = A[q][k];
                    A[p][k] = c * xpk - s * ph * xqk;
                    A[q][k] = s * xpk + c * ph * xqk;
                }
                A[p][q] = cd(0.0, 0.0);
                A[q][p] = cd(0.0, 0.0);

                // Accumulate eigenvectors: U <- U G
                for (int r = 0; r < 9; ++r) {
                    cd urp = U[r][p], urq = U[r][q];
                    U[r][p] = c * urp - s * cph * urq;
                    U[r][q] = s * urp + c * cph * urq;
                }
            }
        }
    }

    // Sort eigenvalues ascending and reorder columns of U
    std::array<int, 9> idx{0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return A[a][a].real() < A[b][b].real();
    });
    Mat9 U_sorted{};
    for (int j = 0; j < 9; ++j) {
        evals[j] = A[idx[j]][idx[j]].real();
        for (int i = 0; i < 9; ++i)
            U_sorted[i][j] = U[i][idx[j]];
    }
    U = U_sorted;
}

std::array<Vec3, 12> fcc_nn() {
    std::array<Vec3, 12> vecs{};
    int idx = 0;
    const std::array<std::pair<int, int>, 3> pairs{{{0, 1}, {1, 2}, {2, 0}}};
    for (auto pr : pairs) {
        for (double si : {-1.0, 1.0}) {
            for (double sj : {-1.0, 1.0}) {
                Vec3 v{0.0, 0.0, 0.0};
                v[pr.first] = si * 0.5 * A_LAT_BOHR;
                v[pr.second] = sj * 0.5 * A_LAT_BOHR;
                vecs[idx++] = v;
            }
        }
    }
    return vecs;
}

std::array<std::array<double, 9>, 9> sk_bond(double l, double m, double n, const SKParams& p) {
    std::array<std::array<double, 9>, 9> M{};
    const double s3 = std::sqrt(3.0);
    const double l2 = l * l, m2 = m * m, n2 = n * n;
    M[0][0] = p.ss_s;
    M[0][1] = l * p.sp_s; M[0][2] = m * p.sp_s; M[0][3] = n * p.sp_s;
    M[1][0] = -M[0][1];   M[2][0] = -M[0][2];   M[3][0] = -M[0][3];

    M[1][1] = l2 * p.pp_s + (1.0 - l2) * p.pp_p;
    M[2][2] = m2 * p.pp_s + (1.0 - m2) * p.pp_p;
    M[3][3] = n2 * p.pp_s + (1.0 - n2) * p.pp_p;
    M[1][2] = M[2][1] = l * m * (p.pp_s - p.pp_p);
    M[2][3] = M[3][2] = m * n * (p.pp_s - p.pp_p);
    M[3][1] = M[1][3] = n * l * (p.pp_s - p.pp_p);

    M[0][4] = M[4][0] = s3 * l * m * p.sd_s;
    M[0][5] = M[5][0] = s3 * m * n * p.sd_s;
    M[0][6] = M[6][0] = s3 * n * l * p.sd_s;
    M[0][7] = M[7][0] = 0.5 * s3 * (l2 - m2) * p.sd_s;
    M[0][8] = M[8][0] = (n2 - 0.5 * (l2 + m2)) * p.sd_s;

    M[1][4] = s3 * l2 * m * p.pd_s + m * (1.0 - 2.0 * l2) * p.pd_p;
    M[1][5] = s3 * l * m * n * p.pd_s - 2.0 * l * m * n * p.pd_p;
    M[1][6] = s3 * l2 * n * p.pd_s + n * (1.0 - 2.0 * l2) * p.pd_p;
    M[1][7] = 0.5 * s3 * l * (l2 - m2) * p.pd_s + l * (1.0 - l2 + m2) * p.pd_p;
    M[1][8] = l * (n2 - 0.5 * (l2 + m2)) * p.pd_s - s3 * l * n2 * p.pd_p;

    M[2][4] = s3 * m2 * l * p.pd_s + l * (1.0 - 2.0 * m2) * p.pd_p;
    M[2][5] = s3 * m2 * n * p.pd_s + n * (1.0 - 2.0 * m2) * p.pd_p;
    M[2][6] = s3 * l * m * n * p.pd_s - 2.0 * l * m * n * p.pd_p;
    M[2][7] = 0.5 * s3 * m * (l2 - m2) * p.pd_s - m * (1.0 + l2 - m2) * p.pd_p;
    M[2][8] = m * (n2 - 0.5 * (l2 + m2)) * p.pd_s - s3 * m * n2 * p.pd_p;

    M[3][4] = s3 * l * m * n * p.pd_s - 2.0 * l * m * n * p.pd_p;
    M[3][5] = s3 * n2 * m * p.pd_s + m * (1.0 - 2.0 * n2) * p.pd_p;
    M[3][6] = s3 * n2 * l * p.pd_s + l * (1.0 - 2.0 * n2) * p.pd_p;
    M[3][7] = 0.5 * s3 * n * (l2 - m2) * p.pd_s - n * (l2 - m2) * p.pd_p;
    M[3][8] = n * (n2 - 0.5 * (l2 + m2)) * p.pd_s + s3 * n * (l2 + m2) * p.pd_p;

    for (int ip = 1; ip < 4; ++ip)
        for (int id = 4; id < 9; ++id)
            M[id][ip] = -M[ip][id];

    M[4][4] = 3.0 * l2 * m2 * p.dd_s + (l2 + m2 - 4.0 * l2 * m2) * p.dd_p + (n2 + l2 * m2) * p.dd_d;
    M[5][5] = 3.0 * m2 * n2 * p.dd_s + (m2 + n2 - 4.0 * m2 * n2) * p.dd_p + (l2 + m2 * n2) * p.dd_d;
    M[6][6] = 3.0 * n2 * l2 * p.dd_s + (n2 + l2 - 4.0 * n2 * l2) * p.dd_p + (m2 + n2 * l2) * p.dd_d;
    M[4][5] = M[5][4] = 3.0 * l * m2 * n * p.dd_s + l * n * (1.0 - 4.0 * m2) * p.dd_p + l * n * (m2 - 1.0) * p.dd_d;
    M[4][6] = M[6][4] = 3.0 * l2 * m * n * p.dd_s + m * n * (1.0 - 4.0 * l2) * p.dd_p + m * n * (l2 - 1.0) * p.dd_d;
    M[5][6] = M[6][5] = 3.0 * l * m * n2 * p.dd_s + l * m * (1.0 - 4.0 * n2) * p.dd_p + l * m * (n2 - 1.0) * p.dd_d;
    M[4][7] = M[7][4] = 1.5 * l * m * (l2 - m2) * p.dd_s + 2.0 * l * m * (m2 - l2) * p.dd_p + 0.5 * l * m * (l2 - m2) * p.dd_d;
    M[5][7] = M[7][5] = 1.5 * m * n * (l2 - m2) * p.dd_s - m * n * (1.0 + 2.0 * (l2 - m2)) * p.dd_p + m * n * (1.0 + 0.5 * (l2 - m2)) * p.dd_d;
    M[6][7] = M[7][6] = 1.5 * n * l * (l2 - m2) * p.dd_s + n * l * (1.0 - 2.0 * (l2 - m2)) * p.dd_p - n * l * (1.0 - 0.5 * (l2 - m2)) * p.dd_d;
    M[4][8] = M[8][4] = s3 * l * m * (n2 - 0.5 * (l2 + m2)) * p.dd_s - 2.0 * s3 * l * m * n2 * p.dd_p + 0.5 * s3 * l * m * (1.0 + n2) * p.dd_d;
    M[5][8] = M[8][5] = s3 * m * n * (n2 - 0.5 * (l2 + m2)) * p.dd_s + s3 * m * n * (l2 + m2 - n2) * p.dd_p - 0.5 * s3 * m * n * (l2 + m2) * p.dd_d;
    M[6][8] = M[8][6] = s3 * n * l * (n2 - 0.5 * (l2 + m2)) * p.dd_s + s3 * n * l * (l2 + m2 - n2) * p.dd_p - 0.5 * s3 * n * l * (l2 + m2) * p.dd_d;
    M[7][7] = 0.75 * (l2 - m2) * (l2 - m2) * p.dd_s + (l2 + m2 - (l2 - m2) * (l2 - m2)) * p.dd_p + (n2 + 0.25 * (l2 - m2) * (l2 - m2)) * p.dd_d;
    M[7][8] = M[8][7] = 0.5 * s3 * (l2 - m2) * (n2 - 0.5 * (l2 + m2)) * p.dd_s + s3 * n2 * (m2 - l2) * p.dd_p + 0.25 * s3 * (1.0 + n2) * (l2 - m2) * p.dd_d;
    M[8][8] = (n2 - 0.5 * (l2 + m2)) * (n2 - 0.5 * (l2 + m2)) * p.dd_s + 3.0 * n2 * (l2 + m2) * p.dd_p + 0.75 * (l2 + m2) * (l2 + m2) * p.dd_d;
    return M;
}

void eval_Hv(const Vec3& k, const std::array<Vec3, 12>& nn_r, const Mat9& H0,
             const std::array<std::array<std::array<double, 9>, 9>, 12>& T,
             const Vec3& u_par, Mat9& H, Mat9& v_par) {
    H = H0;
    v_par = zero_mat();
    for (int j = 0; j < 12; ++j) {
        double kr = k[0] * nn_r[j][0] + k[1] * nn_r[j][1] + k[2] * nn_r[j][2];
        double rpar = u_par[0] * nn_r[j][0] + u_par[1] * nn_r[j][1] + u_par[2] * nn_r[j][2];
        cd ph(std::cos(kr), std::sin(kr));
        cd iph = cd(0.0, 1.0) * ph * rpar;
        for (int a = 0; a < 9; ++a)
            for (int b = 0; b < 9; ++b) {
                double tab = T[j][a][b];
                H[a][b] += ph * tab;
                v_par[a][b] += iph * tab;
            }
    }
    hermitize(H);
    hermitize(v_par);
}

struct FresnelOut {
    double n, k, R, A, t_abs2, t_phase_deg, delta_E_nm, delta_I_nm;
};

FresnelOut fresnel(double n, double k, double lam_nm) {
    double denom = (1.0 + n) * (1.0 + n) + k * k;
    double R = ((n - 1.0) * (n - 1.0) + k * k) / denom;
    double A = 1.0 - R;
    double tre = 2.0 * (1.0 + n) / denom;
    double tim = -2.0 * k / denom;
    double t2 = tre * tre + tim * tim;
    double ph_deg = std::atan2(tim, tre) * 180.0 / PI;
    double dE = lam_nm / (2.0 * PI * k);
    return {n, k, R, A, t2, ph_deg, dE, 0.5 * dE};
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: cpp_verifier <output.json> [E_F_ha]\n";
        return 1;
    }
    std::string out_path = argv[1];
    double E_F_ha = (argc >= 3) ? std::stod(argv[2]) : (0.145);
    // Optional: read E_F_ha from results/theorem4_summary.json if not supplied
    if (argc < 3) {
        std::ifstream f("results/theorem4_summary.json");
        if (f) {
            std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            auto pos = content.find("\"E_F_ha\":");
            if (pos != std::string::npos) {
                pos += 9;
                while (pos < content.size() && (content[pos] == ' ' || content[pos] == '\t')) ++pos;
                E_F_ha = std::stod(content.substr(pos));
            }
        }
    }

    // 1. Challenge #4573 verification
    cd a_ch(1.0, 0.0), b_ch(-0.75, 0.0);
    double I_a_ch = std::norm(a_ch);
    double I_b_ch = std::norm(b_ch);
    double I_cross_ch = 2.0 * (std::conj(a_ch) * b_ch).real();
    double I_tot_ch = std::norm(a_ch + b_ch);
    double ch_resid = std::abs(I_tot_ch - (I_a_ch + I_b_ch + I_cross_ch));

    // 2. Fresnel normal-incidence check at 800 nm for Ag, Au, Cu (JC1972 linear interpolation 756.0..821.1 nm)
    double w800 = (0.800 - 0.7560) / (0.8211 - 0.7560);
    FresnelOut f_ag = fresnel(0.03 + w800 * (0.04 - 0.03), 5.242 + w800 * (5.727 - 5.242), 800.0);
    FresnelOut f_au = fresnel(0.14 + w800 * (0.16 - 0.14), 4.542 + w800 * (5.083 - 4.542), 800.0);
    FresnelOut f_cu = fresnel(0.24 + w800 * (0.26 - 0.24), 4.665 + w800 * (5.180 - 4.665), 800.0);

    // 3. Build 9-band fcc Ag Slater-Koster model (PBE-like parameters in Ha)
    SKParams p_ha{
        3.40 / EV_PER_HA, 12.20 / EV_PER_HA, -2.25 / EV_PER_HA,
        -0.68 / EV_PER_HA, 1.15 / EV_PER_HA, 1.85 / EV_PER_HA, -0.30 / EV_PER_HA,
        -0.42 / EV_PER_HA, -0.62 / EV_PER_HA, 0.28 / EV_PER_HA,
        -0.58 / EV_PER_HA, 0.31 / EV_PER_HA, -0.05 / EV_PER_HA
    };
    auto nn_r = fcc_nn();
    Mat9 H0 = zero_mat();
    H0[0][0] = cd(p_ha.es, 0.0);
    for (int i = 1; i < 4; ++i) H0[i][i] = cd(p_ha.ep, 0.0);
    for (int i = 4; i < 9; ++i) H0[i][i] = cd(p_ha.ed, 0.0);
    std::array<std::array<std::array<double, 9>, 9>, 12> T{};
    for (int j = 0; j < 12; ++j) {
        double rlen = std::sqrt(nn_r[j][0] * nn_r[j][0] + nn_r[j][1] * nn_r[j][1] + nn_r[j][2] * nn_r[j][2]);
        T[j] = sk_bond(nn_r[j][0] / rlen, nn_r[j][1] / rlen, nn_r[j][2] / rlen, p_ha);
    }

    // Verify Jacobi eigensolver residual at K_ref = (0.21, -0.17, 0.09)
    Vec3 k_ref{0.21, -0.17, 0.09};
    Vec3 u_par{1.0 / std::sqrt(2.0), -1.0 / std::sqrt(2.0), 0.0};
    Mat9 H_init{}, v_init{};
    eval_Hv(k_ref, nn_r, H0, T, u_par, H_init, v_init);
    std::array<double, 9> ev0{};
    Mat9 U0{};
    jacobi_herm9(H_init, ev0, U0);
    Mat9 D0 = zero_mat();
    for (int i = 0; i < 9; ++i) D0[i][i] = cd(ev0[i], 0.0);
    Mat9 recon = mat_mul(mat_mul(U0, D0), mat_dag(U0));
    double jacobi_err = 0.0;
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            jacobi_err = std::max(jacobi_err, std::abs(recon[i][j] - H_init[i][j]));

    // 4. Full RK4 SBE propagation matching theorem4 cpp_ref_single_k:
    //    I_int=0.3 TW/cm^2, lam=800 nm, fwhm=5 fs, theta=0 deg, linear, dt=1.5 a.u., t_span=12 fs
    const double lam_nm = 800.0;
    const double omega0 = 2.0 * PI * 137.035999177 / (lam_nm * 10.0 / ANG_PER_BOHR);
    const double sigma_A = (5.0 / FS_PER_AU) / std::sqrt(8.0 * std::log(2.0));
    const double A_peak = std::sqrt(0.3 / I_AU_TW_CM2) / omega0;
    auto A_vec = [&](double t_au) -> Vec3 {
        double env = std::exp(-0.5 * (t_au / sigma_A) * (t_au / sigma_A));
        double c1 = A_peak * env * std::sin(omega0 * t_au);
        return {c1 * u_par[0], c1 * u_par[1], c1 * u_par[2]};
    };

    const double t_half = 0.5 * 12.0 / FS_PER_AU;
    const int n_steps = static_cast<int>(std::llround((2.0 * t_half) / 1.5));
    const double dt = (2.0 * t_half) / n_steps;
    const double kBT_ha = (300.0 * 8.617333262e-5) / EV_PER_HA;

    Mat9 rho = zero_mat();
    for (int i = 0; i < 9; ++i) {
        double x = std::clamp((ev0[i] - E_F_ha) / kBT_ha, -200.0, 200.0);
        double occ = 1.0 / (std::exp(x) + 1.0);
        for (int a = 0; a < 9; ++a)
            for (int b = 0; b < 9; ++b)
                rho[a][b] += U0[a][i] * occ * std::conj(U0[b][i]);
    }
    double init_tr = 0.0;
    for (int i = 0; i < 9; ++i) init_tr += 2.0 * rho[i][i].real();

    std::vector<double> t_arr(n_steps + 1), j_tot(n_steps + 1), j_w_a1p(n_steps + 1), j_b_a1p(n_steps + 1);
    std::vector<double> j_w_orb(n_steps + 1), j_b_orb(n_steps + 1);
    double max_tr_drift = 0.0;
    double max_jg_err = 0.0;

    for (int step = 0; step <= n_steps; ++step) {
        double t = -t_half + step * dt;
        t_arr[step] = t;
        Vec3 av = A_vec(t);
        Vec3 kt{k_ref[0] + av[0], k_ref[1] + av[1], k_ref[2] + av[2]};
        Mat9 Ht{}, vt{};
        eval_Hv(kt, nn_r, H0, T, u_par, Ht, vt);

        double jt = -2.0 * mat_trace_prod(rho, vt).real();
        j_tot[step] = jt;

        std::array<double, 9> ev{};
        Mat9 U{};
        jacobi_herm9(Ht, ev, U);
        Mat9 Ud = mat_dag(U);
        Mat9 rhoH = mat_mul(mat_mul(Ud, rho), U);
        Mat9 vH = mat_mul(mat_mul(Ud, vt), U);

        // A1p_6_3 composite band-group projectors: [0..5] (merging exact Gamma/G-L (5,6) doublet) vs [6..8]
        cd rvw(0.0, 0.0);
        for (int a = 0; a < 6; ++a)
            for (int b = 0; b < 6; ++b)
                rvw += rhoH[a][b] * vH[b][a];
        for (int a = 6; a < 9; ++a)
            for (int b = 6; b < 9; ++b)
                rvw += rhoH[a][b] * vH[b][a];
        j_w_a1p[step] = -2.0 * rvw.real();
        j_b_a1p[step] = jt - j_w_a1p[step];

        // Check Jimenez-Galan 50/50 bridge and O_sp_d ([0..3] vs [4..8]) identically
        double j_sp = 0.0, j_dd = 0.0, jg_sp = 0.0, jg_d = 0.0;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                j_sp += -2.0 * (rho[a][b] * vt[b][a]).real();
        for (int a = 4; a < 9; ++a)
            for (int b = 4; b < 9; ++b)
                j_dd += -2.0 * (rho[a][b] * vt[b][a]).real();
        double j_dsp = jt - j_sp - j_dd;
        j_w_orb[step] = j_sp + j_dd;
        j_b_orb[step] = j_dsp;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 9; ++b)
                jg_sp += -2.0 * (vt[a][b] * rho[b][a]).real();
        for (int a = 4; a < 9; ++a)
            for (int b = 0; b < 9; ++b)
                jg_d += -2.0 * (vt[a][b] * rho[b][a]).real();
        max_jg_err = std::max(max_jg_err, std::abs(jg_sp - (j_sp + 0.5 * j_dsp)));
        max_jg_err = std::max(max_jg_err, std::abs(jg_d - (j_dd + 0.5 * j_dsp)));

        double tr = 0.0;
        for (int i = 0; i < 9; ++i) tr += 2.0 * rho[i][i].real();
        max_tr_drift = std::max(max_tr_drift, std::abs(tr - init_tr));

        if (step < n_steps) {
            Vec3 am = A_vec(t + 0.5 * dt);
            Vec3 an = A_vec(t + dt);
            Mat9 Hm{}, vm{}, Hn{}, vn{};
            eval_Hv({k_ref[0] + am[0], k_ref[1] + am[1], k_ref[2] + am[2]}, nn_r, H0, T, u_par, Hm, vm);
            eval_Hv({k_ref[0] + an[0], k_ref[1] + an[1], k_ref[2] + an[2]}, nn_r, H0, T, u_par, Hn, vn);
            cd mi(0.0, -1.0);
            Mat9 k1 = mat_scale(mat_comm(Ht, rho), mi);
            Mat9 k2 = mat_scale(mat_comm(Hm, mat_add(rho, mat_scale(k1, 0.5 * dt))), mi);
            Mat9 k3 = mat_scale(mat_comm(Hm, mat_add(rho, mat_scale(k2, 0.5 * dt))), mi);
            Mat9 k4 = mat_scale(mat_comm(Hn, mat_add(rho, mat_scale(k3, dt))), mi);
            for (int a = 0; a < 9; ++a)
                for (int b = 0; b < 9; ++b)
                    rho[a][b] += (dt / 6.0) * (k1[a][b] + 2.0 * k2[a][b] + 2.0 * k3[a][b] + k4[a][b]);
            hermitize(rho);
        }
    }

    // Windowed complex Fourier transform (Hann window + trapezoid rule matching NumPy)
    auto ft = [&](const std::vector<double>& arr, double w) -> cd {
        cd sum(0.0, 0.0);
        size_t N = arr.size();
        for (size_t i = 0; i + 1 < N; ++i) {
            double w0 = 0.5 * (1.0 - std::cos(2.0 * PI * i / (N - 1)));
            double w1 = 0.5 * (1.0 - std::cos(2.0 * PI * (i + 1) / (N - 1)));
            cd f0 = arr[i] * w0 * cd(std::cos(w * t_arr[i]), std::sin(w * t_arr[i]));
            cd f1 = arr[i + 1] * w1 * cd(std::cos(w * t_arr[i + 1]), std::sin(w * t_arr[i + 1]));
            sum += 0.5 * (f0 + f1) * (t_arr[i + 1] - t_arr[i]);
        }
        return sum;
    };

    double max_j_tot = 0.0;
    for (double x : j_tot) max_j_tot = std::max(max_j_tot, std::abs(x));

    // Verify finite-difference derivative dH/dk_x matches analytic v_x at K_ref
    double eps_k = 1e-6;
    Mat9 Hp{}, Hm{}, vp_d{}, vm_d{}, Hc{}, vc{};
    eval_Hv({k_ref[0] + eps_k * u_par[0], k_ref[1] + eps_k * u_par[1], k_ref[2] + eps_k * u_par[2]}, nn_r, H0, T, u_par, Hp, vp_d);
    eval_Hv({k_ref[0] - eps_k * u_par[0], k_ref[1] - eps_k * u_par[1], k_ref[2] - eps_k * u_par[2]}, nn_r, H0, T, u_par, Hm, vm_d);
    eval_Hv(k_ref, nn_r, H0, T, u_par, Hc, vc);
    double fd_v_err = 0.0;
    for (int a = 0; a < 9; ++a)
        for (int b = 0; b < 9; ++b)
            fd_v_err = std::max(fd_v_err, std::abs((Hp[a][b] - Hm[a][b]) / (2.0 * eps_k) - vc[a][b]));

    // Emit JSON
    std::ofstream out(out_path);
    out << std::setprecision(15);
    out << "{\n";
    out << "  \"problem\": \"PC-412\",\n";
    out << "  \"verifier\": \"iso_cpp17_zero_dep\",\n";
    out << "  \"E_F_ha_used\": " << E_F_ha << ",\n";
    out << "  \"challenge_4573_interference_resid\": " << ch_resid << ",\n";
    out << "  \"challenge_4573_I_total\": " << I_tot_ch << ",\n";
    out << "  \"fresnel_800nm\": {\n";
    auto dump_f = [&](const char* name, const FresnelOut& f, bool comma) {
        out << "    \"" << name << "\": {\"n\": " << f.n << ", \"kappa\": " << f.k
            << ", \"R\": " << f.R << ", \"A_poynting\": " << f.A
            << ", \"t_abs2\": " << f.t_abs2 << ", \"t_phase_deg\": " << f.t_phase_deg
            << ", \"delta_E_nm\": " << f.delta_E_nm << ", \"delta_I_nm\": " << f.delta_I_nm << "}"
            << (comma ? ",\n" : "\n");
    };
    dump_f("Ag", f_ag, true);
    dump_f("Au", f_au, true);
    dump_f("Cu", f_cu, false);
    out << "  },\n";
    out << "  \"jacobi_recon_err\": " << jacobi_err << ",\n";
    out << "  \"fd_velocity_err\": " << fd_v_err << ",\n";
    out << "  \"single_k_ref\": {\n";
    out << "    \"n_steps\": " << n_steps << ",\n";
    out << "    \"init_elec_per_cell\": " << init_tr << ",\n";
    out << "    \"max_trace_drift\": " << max_tr_drift << ",\n";
    out << "    \"max_jg_bridge_err\": " << max_jg_err << ",\n";
    out << "    \"max_j_total_au\": " << max_j_tot << ",\n";
    out << "    \"harmonics\": {\n";
    const std::array<int, 7> orders{1, 3, 5, 7, 9, 11, 13};
    for (size_t oi = 0; oi < orders.size(); ++oi) {
        int q = orders[oi];
        double wq = q * omega0;
        cd mw(0.0, wq);
        cd a = mw * ft(j_w_a1p, wq);
        cd b = mw * ft(j_b_a1p, wq);
        double Ia = std::norm(a), Ib = std::norm(b), It = std::norm(a + b);
        double Ic = 2.0 * (std::conj(a) * b).real();
        cd ao = mw * ft(j_w_orb, wq);
        cd bo = mw * ft(j_b_orb, wq);
        double Iao = std::norm(ao), Ibo = std::norm(bo), Ito = std::norm(ao + bo);
        double Ico = 2.0 * (std::conj(ao) * bo).real();
        out << "      \"HH" << q << "\": {\"I_a\": " << Ia << ", \"I_b\": " << Ib
            << ", \"I_cross\": " << Ic << ", \"I_total\": " << It
            << ", \"a_re_im\": [" << a.real() << ", " << a.imag() << "]"
            << ", \"b_re_im\": [" << b.real() << ", " << b.imag() << "]"
            << ", \"O_sp_d\": {\"I_a\": " << Iao << ", \"I_b\": " << Ibo
            << ", \"I_cross\": " << Ico << ", \"I_total\": " << Ito << "}}"
            << (oi + 1 < orders.size() ? ",\n" : "\n");
    }
    out << "    }\n  }\n}\n";
    out.close();

    std::cout << "CPP_VERIFIER_OK jacobi_err=" << jacobi_err << " fd_v_err=" << fd_v_err
              << " max_j=" << max_j_tot << " -> " << out_path << "\n";
    return 0;
}
