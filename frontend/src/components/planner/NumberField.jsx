/** A labelled number input; min and max come from the backend's parameter limits. */
export default function NumberField({ id, label, value, limits, onChange, placeholder, hint, step = 1, disabled = false }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type="number"
        inputMode="decimal"
        min={limits?.minimum}
        max={limits?.maximum}
        step={step}
        value={value}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      />
      {hint && <div className="fh">{hint}</div>}
    </div>
  );
}
