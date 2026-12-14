//! Runs `examples/articulated_arm.rs`, the example in `docs/ARTICULATED.md`, so that it is built
//! and checked in CI.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../examples/articulated_arm.rs"]
#[allow(dead_code)]
mod example;

#[test]
fn the_documented_example_recovers_the_angle_and_the_root() {
    let outcome = example::run().unwrap();
    assert!(
        outcome.angle_error_rad.1 < 0.03,
        "angle error {:?}",
        outcome.angle_error_rad
    );
    assert!(outcome.angle_error_rad.1 < outcome.angle_error_rad.0);
    assert!(
        outcome.root_error_m.1 < 3e-3,
        "root error {:?}",
        outcome.root_error_m
    );
    assert_eq!(outcome.solution.at_limit, [false]);
    assert!(outcome.solution.refined.improved());
}
