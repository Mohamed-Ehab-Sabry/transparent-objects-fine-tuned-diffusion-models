"""
Gemini agent for PRISM. It OPERATES THE PROJECT'S OWN GENERATIVE MODELS through tools:
diffusion_ft, GANs (vanilla / conditional / BiGAN / latent-walk), autoencoders
(vanilla / denoising / sparse / stacked / contractive), VAE and the autoregressive models
(direct / FVSBN / NADE), plus their XAI methods.

Tools:  list_models -> generate_with_model -> rate_image -> explain_model -> ... -> finish

This file does NOT import main.py (avoids a circular import). main.py passes in `tools`,
plain Python callables that wrap its existing model code.

Needs:  pip install google-genai
Env:    GEMINI_API_KEY   your key (backend only, never in the frontend)
        GEMINI_MODEL     e.g. gemini-3.8-flash
        GEMINI_FALLBACK_MODEL   optional: other models, separated by commas, used in order when
                                one is overloaded or out of quota
"""
from __future__ import annotations

import io
import logging
import os
import threading
from typing import Any, Callable

log = logging.getLogger("gan_api.agent")

MAX_GENERATIONS = 8     # hard caps, enforced in code (not only in the prompt)
MAX_EXPLAIN = 3
RETRY_DELAYS = (2, 5, 10, 20)       # seconds between tries while Gemini is overloaded
BUSY_CODES = {500, 502, 503, 504}   # temporary server-side errors: worth another try
SKIP_CODES = {404, 429}             # model not available / out of quota: only another model can help
PASS_AVERAGE = 4.0      # average of the 5 rating criteria at which a refine-goal can stop
CRITERIA = ["refraction", "highlights", "caustics", "edges", "background"]

SYSTEM = f"""You are the agent of PRISM, a studio built around OUR OWN trained generative models for
transparent objects (glass, lenses, prisms, liquid containers, crystals). You work ONLY by calling the
tools, which run those models. Never describe or invent an image you did not generate, and never say a
model produced something unless you called it.

Workflow
1. Call list_models first (once). It shows every model, how it takes input, and whether its weights
   are available. Never call an unavailable model; if the goal needs one, say so in your summary.
2. Choose models that fit the goal. Typical roles:
   - diffusion_ft: text -> image, our best model (LoRA-fine-tuned Stable Diffusion).
   - conditional_gan: class-conditioned (cup, bottle, bowl, prism, other).
   - vanilla_gan, bigan, latent_walk_gan, vae: sample images from a seed (latent_walk_gan blends two seeds).
   - denoising_ae, sparse_ae, stacked_ae, contractive_ae, vanilla_ae: image -> image reconstruction of an
     image you already generated (pass source_image_id).
   - ar_direct, ar_fvsbn, ar_nade: low-resolution autoregressive pixel sampling from a seed.
3. After EVERY image call rate_image and score 1-5: {", ".join(CRITERIA)}. Be strict and honest
   (1 = absent/wrong, 3 = acceptable, 5 = excellent). Judge the image as it is and mention a model's
   limits (resolution, blur) in the notes.
4. Match the strategy to the goal:
   - "make / improve an image": iterate, mainly on diffusion_ft. Change ONE or TWO things per try
     (prompt wording, lighting, background, seed, guidance_scale 5-12). Do not repeat prompt+seed.
   - "compare / which model is best": generate one image per relevant AVAILABLE model with comparable
     inputs, rate each, then rank them.
   - "pipeline / reconstruct": generate first, then chain image-to-image models with source_image_id.
5. When a result is weak and you do not know why, call explain_model (XAI) on the model that made it,
   then act on what it says. It is slow: use it sparingly.
6. Budget: at most {MAX_GENERATIONS} images and {MAX_EXPLAIN} explanations. When done (or out of budget)
   call finish with the best image_id and a short summary naming the models you used, what you saw,
   and what you changed or concluded."""


def _declarations(types):
    S = types.Schema
    T = types.Type
    img_ref = S(type=T.STRING, description="image_id of an earlier image (e.g. img_2) to use as input.")
    common = {
        "prompt": S(type=T.STRING, description="Text prompt (diffusion_ft only). No trigger word."),
        "seed": S(type=T.INTEGER, description="Random seed (default 42)."),
        "target_class": S(type=T.STRING, description="conditional_gan class: cup, bottle, bowl, prism or other."),
        "latent_z": S(type=T.NUMBER, description="Latent slider -3..3 for latent models (default 0)."),
        "source_image_id": img_ref,
    }
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="list_models",
            description="List every generative model in the project: id, family, how it takes input, "
                        "and whether its weights are available. Call this first."),
        types.FunctionDeclaration(
            name="generate_with_model",
            description="Run ONE of our trained models and get ONE image (returns image_id). "
                        "Use the model_id and the input fields shown by list_models.",
            parameters=S(type=T.OBJECT, properties={
                "model_id": S(type=T.STRING, description="e.g. diffusion_ft, conditional_gan, bigan, vae, "
                                                         "denoising_ae, ar_nade ..."),
                **common,
                "guidance_scale": S(type=T.NUMBER, description="diffusion_ft CFG scale, 5-12 (default 7.5)."),
                "seed_2": S(type=T.INTEGER, description="latent_walk_gan: second seed."),
                "alpha": S(type=T.NUMBER, description="latent_walk_gan: blend 0..1 between the two seeds."),
            }, required=["model_id"])),
        types.FunctionDeclaration(
            name="rate_image",
            description="Record your 1-5 scores for an image you just looked at.",
            parameters=S(type=T.OBJECT, properties={
                "image_id": S(type=T.STRING),
                **{c: S(type=T.INTEGER, description=f"1-5 score for {c}") for c in CRITERIA},
                "notes": S(type=T.STRING, description="One or two sentences on what is wrong/right."),
            }, required=["image_id", *CRITERIA, "notes"])),
        types.FunctionDeclaration(
            name="explain_model",
            description="Run an XAI method on one of our models. Methods: diffusion_ft -> daam "
                        "(set target_token to a prompt word), input_perturbation (word influence), "
                        "channel_ablation (set mute_channel=true); ar_* -> input_perturbation, cross_attention, "
                        "integrated_gradients; GANs and vae -> input_perturbation, grad_cam, latent_traversal, "
                        "latent_dimension_walk, channel_ablation; GANs and stacked_ae -> self_attention; vanilla_ae -> cross_attention; other "
                        "autoencoders -> input_perturbation, grad_cam. "
                        "Image-input models need source_image_id. Unsupported combinations return an error. Slow.",
            parameters=S(type=T.OBJECT, properties={
                "model_id": S(type=T.STRING),
                "xai_method": S(type=T.STRING, description="daam | input_perturbation | cross_attention | "
                                                           "integrated_gradients | grad_cam | self_attention | "
                                                           "latent_traversal | latent_dimension_walk | "
                                                           "channel_ablation"),
                **common,
                "target_token": S(type=T.STRING, description="Prompt word for daam."),
                "mute_channel": S(type=T.BOOLEAN, description="channel_ablation: actually mute the channels."),
            }, required=["model_id", "xai_method"])),
        types.FunctionDeclaration(
            name="finish",
            description="Stop and return the best result.",
            parameters=S(type=T.OBJECT, properties={
                "best_image_id": S(type=T.STRING),
                "final_prompt": S(type=T.STRING, description="Final prompt, if a text model was used."),
                "summary": S(type=T.STRING)}, required=["best_image_id", "summary"])),
    ])]


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _ask_gemini(client, models: list[str], contents: list, cfg, emit, cancel: threading.Event):
    """One Gemini call. An overloaded model gets one quick retry if there is another model to switch to;
    the last model gets every retry in RETRY_DELAYS.
    `models` keeps only the model that answered, so the rest of the run stays on it."""
    from google.genai import errors

    while True:
        last = len(models) == 1
        for delay in (*(RETRY_DELAYS if last else RETRY_DELAYS[:1]), None):
            try:
                return client.models.generate_content(model=models[0], contents=contents, config=cfg)
            except errors.APIError as exc:
                if exc.code not in BUSY_CODES and (last or exc.code not in SKIP_CODES):
                    raise
                log.warning("%s is not answering (%s)", models[0], exc.code)
                if delay is None or exc.code in SKIP_CODES:
                    break
                emit({"type": "thought", "text": f"Gemini is busy. Trying again in {delay} seconds..."})
                if cancel.wait(delay):
                    return None
        if last:
            raise RuntimeError(f"Gemini ({models[0]}) is overloaded right now. Try again in a few minutes, "
                               "or set another GEMINI_MODEL in .env.")
        models.pop(0)
        emit({"type": "thought", "text": f"That model is not available right now. Switching to {models[0]}."})


def run_agent(
    goal: str,
    tools: dict[str, Callable[..., tuple[dict, Any]]],
    emit: Callable[[dict], None],
    cancel: threading.Event | None = None,
    max_turns: int = 30,
) -> dict:
    """tools[name](**args) -> (result_dict_for_the_model, extra).
       generate_with_model: extra = PIL image;  explain_model: extra = heat-map data-URL (UI only);
       list_models: extra = None.   emit(event) is called for every step so the UI can stream it."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    model = os.getenv("GEMINI_MODEL")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set on the backend.")
    if not model:
        raise RuntimeError("GEMINI_MODEL is not set (e.g. gemini-3.8-flash).")

    client = genai.Client(api_key=api_key)
    cancel = cancel or threading.Event()
    names = [model, *os.getenv("GEMINI_FALLBACK_MODEL", "").split(",")]
    models = list(dict.fromkeys(n.strip() for n in names if n.strip()))
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=_declarations(types),
        # we run the loop ourselves: we need the limits, the images and the streaming
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.4,
    )
    contents: list = [types.Content(role="user", parts=[types.Part.from_text(text=goal)])]

    images: dict[str, Any] = {}      # image_id -> PIL image
    meta: dict[str, dict] = {}       # image_id -> {model_id, prompt, seed, ...}
    ratings: dict[str, float] = {}   # image_id -> average
    n_gen = n_explain = 0

    def best_id() -> str | None:
        if ratings:
            return max(ratings, key=ratings.get)
        return next(reversed(images), None)

    def gallery() -> list[dict]:
        return [{"image_id": i, "model_id": meta[i].get("model_id"), "average": ratings.get(i),
                 "image": images[i]} for i in images]

    def finish_event(bid, final_prompt, summary) -> dict:
        return {"type": "done", "best_image_id": bid,
                "final_prompt": final_prompt or (meta.get(bid) or {}).get("prompt"),
                "summary": summary, "image": images.get(bid),
                "best_model_id": (meta.get(bid) or {}).get("model_id"), "gallery": gallery()}

    def with_source(args: dict) -> dict:
        """source_image_id (a string the model sends) -> source_image (the PIL image the tool needs)."""
        args = dict(args)
        sid = args.pop("source_image_id", None)
        if sid:
            if sid not in images:
                raise ValueError(f"Unknown source_image_id '{sid}'. Known images: {list(images) or 'none yet'}.")
            args["source_image"] = images[sid]
        return args

    for _ in range(max_turns):
        if cancel.is_set():
            return {"summary": "Cancelled."}

        resp = _ask_gemini(client, models, contents, cfg, emit, cancel)
        if resp is None:
            return {"summary": "Cancelled."}
        if not resp.candidates or resp.candidates[0].content is None:
            raise RuntimeError("Gemini returned no content (blocked or empty response).")
        # Keep the model turn exactly as returned: it carries the thought signatures that
        # newer Gemini models require when you send function results back.
        contents.append(resp.candidates[0].content)

        text = "".join(p.text for p in (resp.candidates[0].content.parts or []) if getattr(p, "text", None))
        if text.strip():
            emit({"type": "thought", "text": text.strip()})

        calls = resp.function_calls or []
        if not calls:
            contents.append(types.Content(role="user", parts=[types.Part.from_text(
                text="Continue: call a tool, or call finish if you are done.")]))
            continue

        response_parts: list = []
        image_parts: list = []
        for c in calls:
            args = dict(c.args or {})
            result: dict
            img = None
            extra: dict = {}

            if c.name == "finish":
                bid = args.get("best_image_id") or best_id()
                if not images:
                    result = {"error": "You have not generated any image yet. Call generate_with_model first."}
                    emit({"type": "step", "name": "finish", "args": args, "result": result})
                    response_parts.append(types.Part.from_function_response(name=c.name, response=result))
                    continue
                done = finish_event(bid, args.get("final_prompt"), args.get("summary", ""))
                emit(done)
                return done

            try:
                if c.name == "list_models":
                    result, _ = tools["list_models"]()

                elif c.name == "generate_with_model":
                    if n_gen >= MAX_GENERATIONS:
                        result = {"error": f"Generation budget ({MAX_GENERATIONS}) used up. Call finish now."}
                    else:
                        call_args = with_source(args)
                        result, img = tools["generate_with_model"](**call_args)
                        n_gen += 1
                        iid = f"img_{n_gen}"
                        images[iid] = img
                        meta[iid] = {"model_id": args.get("model_id"), "prompt": args.get("prompt"),
                                     "seed": args.get("seed", 42), "guidance_scale": args.get("guidance_scale"),
                                     "source_image_id": args.get("source_image_id")}
                        result = {"image_id": iid, **result, "generations_left": MAX_GENERATIONS - n_gen}
                        extra = {"image_id": iid, **meta[iid]}

                elif c.name == "rate_image":
                    iid = args.get("image_id")
                    scores = {k: max(1, min(5, int(args.get(k, 1)))) for k in CRITERIA}
                    avg = round(sum(scores.values()) / len(scores), 2)
                    if iid in images:
                        ratings[iid] = avg
                    verdict = "pass" if avg >= PASS_AVERAGE else "retry"
                    if verdict == "retry" and n_gen >= MAX_GENERATIONS:
                        verdict = "out_of_budget_call_finish"
                    result = {"average": avg, "verdict": verdict,
                              "note": "For compare/pipeline goals keep going until every planned model is done."}
                    extra = {"image_id": iid, "model_id": (meta.get(iid) or {}).get("model_id"),
                             "scores": scores, "average": avg, "verdict": verdict,
                             "notes": args.get("notes", "")}

                elif c.name == "explain_model":
                    if n_explain >= MAX_EXPLAIN:
                        result = {"error": f"Explain budget ({MAX_EXPLAIN}) used up. Act on what you know or finish."}
                    else:
                        n_explain += 1
                        result, heat = tools["explain_model"](**with_source(args))
                        extra = {"heatmap": heat}   # UI only; the model gets the numbers and summary
                else:
                    result = {"error": f"Unknown tool {c.name}"}
            except Exception as exc:  # tool failures go back to the model instead of killing the run
                log.exception("tool %s failed", c.name)
                detail = getattr(exc, "detail", None) or str(exc)
                result = {"error": f"{type(exc).__name__}: {detail}"}
                img = None
                extra = {}

            emit({"type": "step", "name": c.name, "args": args, "result": result,
                  "image": img, **extra})
            response_parts.append(types.Part.from_function_response(name=c.name, response=result))
            if img is not None:
                image_parts += [types.Part.from_text(
                    text=f"This is {result.get('image_id')} (made by {args.get('model_id')}):"),
                    types.Part.from_bytes(data=_png(img), mime_type="image/png")]

        contents.append(types.Content(role="user", parts=response_parts))
        if image_parts:
            # sent as its own user turn so it works whether or not the model accepts images
            # inside function responses
            contents.append(types.Content(role="user", parts=image_parts))

    bid = best_id()
    done = finish_event(bid, None, "Stopped after the maximum number of steps; showing the best-rated image.")
    emit(done)
    return done
