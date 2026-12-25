import logging
import os
import re


def resolve_run_name(base_name: str, save_model_dir: str = "saved_model", log_dir: str = "logtrain") -> str:
    """Tự động tăng hậu tố phiên bản (_v1, _v2, ...) để không ghi đè các lần chạy trước."""
    pattern = re.compile(rf"^{re.escape(base_name)}_v(\d+)(?:_best\.pt|\.log)$")
    max_ver = 0
    for folder in (save_model_dir, log_dir):
        if folder and os.path.isdir(folder):
            for fname in os.listdir(folder):
                m = pattern.match(fname)
                if m:
                    max_ver = max(max_ver, int(m.group(1)))
    return f"{base_name}_v{max_ver + 1}"


def setup_logger(name: str = "raw_multimodal", log_file: str = None, log_dir: str = None) -> logging.Logger:
    """Tạo logger ghi bảng căn cột sạch sẽ đồng thời ra màn hình console và file trong logtrain/."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    close_logger(logger)

    fmt = logging.Formatter("%(message)s")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        target_path = (
            os.path.join(log_dir, log_file)
            if (log_dir and not os.path.isabs(log_file) and os.path.dirname(log_file) != log_dir)
            else log_file
        )
        parent_dir = os.path.dirname(target_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        fh = logging.FileHandler(target_path, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def close_logger(logger: logging.Logger):
    if logger is None:
        return
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)
