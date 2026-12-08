pub mod core_cam;

use nalgebra::{Matrix3, Vector3};

// rotate p,q column
pub fn rotate_pair(u: &mut Matrix3<f64>, v: &mut Matrix3<f64>, p: usize, q: usize) {
    // alpha, beta, gamma -> zeta -> t -> c, s -> appliquer la rotation aux colonnes p et q de u ET de v
    let alpha = u.column(p).dot(&u.column(p));
    let beta = u.column(q).dot(&u.column(q));
    let gamma = u.column(p).dot(&u.column(q));
    if gamma == 0.0 {
        return;
    }
    let zeta = (beta - alpha) / (2.0 * gamma);
    let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = c * t;
    let up = u.column(p).clone_owned();
    let uq = u.column(q).clone_owned();
    u.set_column(p, &(c * up - s * uq));
    u.set_column(q, &(s * up + c * uq));
    let vp = v.column(p).clone_owned();
    let vq = v.column(q).clone_owned();
    v.set_column(p, &(c * vp - s * vq));
    v.set_column(q, &(s * vp + c * vq));
}

pub fn jacobi(a: &Matrix3<f64>) -> (Matrix3<f64>, Matrix3<f64>) {
    let mut u = *a;
    let mut v = Matrix3::identity();
    for _ in 0..10 {
        rotate_pair(&mut u, &mut v, 0, 2);
        rotate_pair(&mut u, &mut v, 0, 1);
        rotate_pair(&mut u, &mut v, 1, 2);
    }
    (u, v)
}

pub fn svd(a: &Matrix3<f64>) -> (Matrix3<f64>, Vector3<f64>, Matrix3<f64>) {
    let (u, v) = jacobi(a);
    let mut sigma = Vector3::zeros();
    let mut u_unit = u;
    for i in 0..3 {
        sigma[i] = u.column(i).norm();
        u_unit.set_column(i, &(u.column(i) / sigma[i]));
    }
    (u_unit, sigma, v)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn une_rotation_rend_deux_colonnes_perpendiculaires() {
        let a = Matrix3::new(4.0, 1.0, 2.0, 2.0, 3.0, 0.5, 1.0, 0.5, 5.0);
        let (mut u, mut v) = (a, Matrix3::identity());
        rotate_pair(&mut u, &mut v, 0, 1);
        assert!(u.column(0).dot(&u.column(1)).abs() < 1e-12); // colonnes 0 et 1 perpendiculaires
        assert!((u - a * v).norm() < 1e-12); // on a toujours U = A·V
        assert!((v.transpose() * v - Matrix3::identity()).norm() < 1e-12); // V reste orthogonale
    }
    #[test]
    fn dix_balayages_rendent_toutes_les_colonnes_perpendiculaires() {
        let a = Matrix3::new(4.0, 1.0, 2.0, 2.0, 3.0, 0.5, 1.0, 0.5, 5.0);
        let (u, v) = jacobi(&a);
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            assert!(u.column(p).dot(&u.column(q)).abs() < 1e-12);
        }
        assert!((u - a * v).norm() < 1e-12);
        assert!((v.transpose() * v - Matrix3::identity()).norm() < 1e-12);
    }
    #[test]
    fn svd_reconstruit_a() {
        let a = Matrix3::new(4.0, 1.0, 2.0, 2.0, 3.0, 0.5, 1.0, 0.5, 5.0);
        let (u, sigma, v) = svd(&a);
        // A = U·D·Vᵀ
        assert!((u * Matrix3::from_diagonal(&sigma) * v.transpose() - a).norm() < 1e-12);
        // U a des colonnes de longueur 1, orthogonales
        assert!((u.transpose() * u - Matrix3::identity()).norm() < 1e-12);
        // la somme des σ² vaut la somme des carrés de tous les coefficients de A
        assert!((sigma.norm_squared() - a.norm_squared()).abs() < 1e-10);
    }
    #[test]
    fn les_sigma_sont_tries_et_a_reste_reconstruit() {
        let a = Matrix3::new(4.0, 1.0, 2.0, 2.0, 3.0, 0.5, 1.0, 0.5, 5.0);
        let (u, sigma, v) = svd(&a);
        assert!(sigma[0] >= sigma[1] && sigma[1] >= sigma[2]);
        assert!((u * Matrix3::from_diagonal(&sigma) * v.transpose() - a).norm() < 1e-12);
    }
}
