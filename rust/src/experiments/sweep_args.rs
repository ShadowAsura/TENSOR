//! `--sweep name=v,v` parsing for `torch-sweep` (mirrors `parse_sweep` and
//! `combine_sweeps` in `experiments/sweep.py`).

use crate::experiments::runner::{is_integer_parameter, sweep_parameter};

/// Parse `name=value,value` into the canonical parameter and its values.
pub fn parse_sweep(text: &str) -> Result<(String, Vec<f64>), String> {
    let Some((name, raw)) = text.split_once('=') else { return Err("sweeps use name=value,value".into()) };
    let Some(canonical) = sweep_parameter(&name.trim().to_lowercase()) else {
        return Err(format!("unknown sweep {name:?}"));
    };
    let values = raw
        .split(',')
        .filter(|p| !p.is_empty())
        .map(|p| p.trim().parse::<f64>().map_err(|_| "sweep values must be numeric".to_string()))
        .collect::<Result<Vec<f64>, String>>()?;
    if values.is_empty() {
        return Err("a sweep needs at least one value".into());
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err("sweep values must be finite".into());
    }
    for (i, v) in values.iter().enumerate() {
        if values[..i].contains(v) {
            return Err("sweep values must be unique".into());
        }
    }
    if is_integer_parameter(canonical) && values.iter().any(|v| *v != v.trunc()) {
        return Err(format!("{name} values must be integers"));
    }
    Ok((canonical.to_string(), values))
}

/// Reject a parameter swept twice.
pub fn combine_sweeps(parsed: Vec<(String, Vec<f64>)>) -> Result<Vec<(String, Vec<f64>)>, String> {
    let mut out: Vec<(String, Vec<f64>)> = Vec::new();
    for (name, values) in parsed {
        if out.iter().any(|(n, _)| *n == name) {
            return Err(format!("{} was swept more than once", name.replace('_', "-")));
        }
        out.push((name, values));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_names_and_integer_parameters() {
        assert_eq!(parse_sweep("max-staleness=1,3.5").unwrap(), ("max_staleness".into(), vec![1.0, 3.5]));
        assert_eq!(parse_sweep(" Sample-Size =2,3").unwrap(), ("sample_size".into(), vec![2.0, 3.0]));
        assert_eq!(parse_sweep("staleness=2").unwrap().0, "max_staleness");
        assert!(parse_sweep("radius=1.5,2").unwrap_err().contains("integers"));
        assert!(parse_sweep("interval=0.5,0.5").unwrap_err().contains("unique"));
        assert!(parse_sweep("interval=nan,0.5").unwrap_err().contains("finite"));
        assert!(parse_sweep("interval=inf").unwrap_err().contains("finite"));
        assert!(parse_sweep("interval=abc").unwrap_err().contains("numeric"));
        assert!(parse_sweep("interval=,").unwrap_err().contains("at least one"));
        assert!(parse_sweep("interval").unwrap_err().contains("name=value"));
        assert!(parse_sweep("bogus=1").unwrap_err().contains("unknown sweep"));
        let dup = combine_sweeps(vec![("radius".into(), vec![1.0]), ("radius".into(), vec![2.0])]);
        assert!(dup.unwrap_err().contains("more than once"));
    }

    #[test]
    fn accepts_scaling_and_cell_parameters() {
        assert_eq!(parse_sweep("nodes=24,96").unwrap(), ("nodes".into(), vec![24.0, 96.0]));
        assert_eq!(parse_sweep("arrival-rate=2.5,5").unwrap(), ("arrival_rate".into(), vec![2.5, 5.0]));
        assert_eq!(parse_sweep("jobs=100,200").unwrap().0, "jobs");
        assert!(parse_sweep("nodes=24.5").is_err());
        assert_eq!(parse_sweep("cell-size=4,8").unwrap().0, "cell_size");
        assert_eq!(parse_sweep("contacts=3,5").unwrap().0, "contacts");
        assert_eq!(parse_sweep("cell-hops=0,2").unwrap().0, "cell_hops");
    }
}
