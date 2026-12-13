# Android and Linux tracking test scenes

Open these fixtures at full-screen brightness and avoid display glare.

| Fixture | Expected result |
| --- | --- |
| [`../marker-80mm.svg`](../marker-80mm.svg) | One marker locks; move around it to inspect pose-locked cube tracking. |
| [`moving-marker.html`](moving-marker.html) | One marker translates and rotates; tracking should follow it continuously. |
| [`two-markers.svg`](two-markers.svg) | Equal unidentified markers should report ambiguity rather than choosing one arbitrarily. |
| [`different-markers.svg`](different-markers.svg) | Different anonymous quadrilateral candidates are rendered, but stable IDs and physical layouts still come from an external decoder. |
| [`continuity-markers.html`](continuity-markers.html) | Lock while one marker is visible, then verify the cube stays on it after the second marker appears. |

For marker-loss timeout, lock on the 80 mm marker and then point the camera at a genuinely
featureless surface. The demo should enter visual fallback briefly and then report
`MARKER TIMEOUT` after two seconds.

These are deliberately unencoded black squares. To distinguish marker IDs or assign different
physical sizes in a product, decode identity in the application and provide
`IdentifiedMarkerObservation` plus `MarkerDefinition` to `cad-pose`.
