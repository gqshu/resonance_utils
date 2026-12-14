"""The soundscape factory: every type of pack/catalog.py through the same stages, with `ss` as the
backend and `ss portal` as its front end.

    seed      what a type is made from: prompts, reference recordings, finished tracks
    build     generated takes and their variations, with QA (build/<type>/)
    pack      the deployed tracks the app downloads (deploy/packs/<type>/)

Each type keeps its own tuned generator (nature/, soul/, instrument/, and next the seeded types);
the factory only gives them one view and one way to run them:

    view.py   what each type has at each stage, in one record shape the portal shows
    jobs.py   `ss` commands run one at a time in the background, with their logs
    portal.py the web page (ss portal): listen, rate, tag, accept, and start the next stage
"""
