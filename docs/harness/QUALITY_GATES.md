# VSPCB Quality Gates

## Viewer and video outputs

- Open a saved scene through `view_point_clouds.py` and use the affected controls in a browser. For timing or selection changes, scrub and play the clip, then switch the affected model or backend. Check that the selected frame stays aligned across RGB, cloud geometry, and masks where present. For layout changes, exercise desktop and narrow layouts with the relevant pointer or touch input.
- For scene export or registration changes, check that the viewer can serve the cloud and RGB files referenced by the run, including the first and last RGB frames. Compare the number of frames with the timeline offsets and the final offset with the PLY vertex count where a timeline is present.
- For tracker changes, include frames between prompts so a propagation regression can be caught.

## Benchmark and comparison results

- Record the dataset split, sequence or camera selection, sampling, metric definition and units, valid-pixel or overlap policy, and model settings. Compare models on matching inputs and scoring rules.
- Generate or cross-check published tables against saved result files. State whether the result covers a held-out split or a sampled subset, and give the frame or clip count. Check that comparison images use matching scene frames and identify the models and backends shown.

## Local output cleanup

- When cleanup is requested, list the candidate paths and inspect viewer reports, source-frame manifests, and benchmark references for dependencies. Preview the retained viewer catalog and RGB sequences with the candidates excluded. Recycle the verified candidates where recovery is available, then recheck the retained assets and benchmark reports.
- If a helper is needed to reproduce a maintained artifact, document its command and inputs alongside that artifact. Keep disposable scripts in scratch space.

## Portable tools

- For a transfer request, include the entry points, dependencies, and a README with input and output layouts. Try the delivered package outside the checkout and exercise any legacy commands affected by the change.
- Test the capabilities the tool uses, such as decoding its input or writing its output format. When source data is available, check a bounded real sample and report its coverage.
