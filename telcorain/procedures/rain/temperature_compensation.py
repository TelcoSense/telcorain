import numpy as np

from telcorain.handlers import logger


def apply_temperature_correction(link, config):
    """Return False for excluded links. Fit only paired, finite observations."""
    if not (config["is_temp_filtered"] or config["is_temp_compensated"]):
        return True

    signal = link.trsl.values.copy()
    temperature = link.temperature_tx.values
    pairs = []
    correlations = []
    for trsl, temp in zip(signal, temperature):
        valid = np.isfinite(trsl) & np.isfinite(temp)
        x, y = temp[valid], trsl[valid]
        # Preserve the requirement for usable correlations on both channels.
        if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
            return True
        pairs.append((x, y))
        correlations.append(np.corrcoef(x, y)[0, 1])

    if not any(abs(r) >= config["correlation_threshold"] for r in correlations):
        return True
    if config["is_temp_filtered"]:
        logger.debug("Temperature filter excluded CML %s", link.cml_id.item())
        return False

    for trsl, temp, (x, y) in zip(signal, temperature, pairs):
        slope = np.polyfit(x, y, 1)[0]
        warm = np.isfinite(temp) & (temp >= 21)
        trsl[warm] -= slope * (temp[warm] - 21)
    link["trsl"] = (link.trsl.dims, signal)
    return True
