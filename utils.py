# Adapted from https://github.com/huggingface/trl/issues/2671
def make_input_require_grads(model, requires_grad=True):
    if requires_grad:
        if hasattr(model, "enable_input_require_grads") and hasattr(model, "_require_grads_hook"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            embeddings = model.get_input_embeddings()
            hook_attr = "_require_grads_hook"
            if getattr(embeddings, hook_attr, None) is None:
                handle = embeddings.register_forward_hook(make_inputs_require_grad)
                setattr(embeddings, hook_attr, handle)
    else:
        if hasattr(model, "disable_input_require_grads") and hasattr(model, "_require_grads_hook"):
            model.disable_input_require_grads()
        else:
            embeddings = model.get_input_embeddings()
            hook_attr = "_require_grads_hook"
            handle = getattr(embeddings, hook_attr, None)
            if handle is not None:
                try:
                    handle.remove()
                finally:
                    try:
                        delattr(embeddings, hook_attr)
                    except Exception:
                        pass

    return model
