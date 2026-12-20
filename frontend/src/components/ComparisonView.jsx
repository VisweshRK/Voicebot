import React from "react";

function formatINR(price) {
  if (price === null || price === undefined || Number.isNaN(Number(price))) {
    return "Not specified";
  }
  return `₹${Math.round(Number(price)).toLocaleString("en-IN")}`;
}

export default function ComparisonView({ products }) {
  if (!products || products.length < 2) return null;
  const rows = [
    { label: "Price", render: (p) => formatINR(p.price) },
    { label: "Colour", render: (p) => p.colour || "Not specified" },
    { label: "Material", render: (p) => p.material || "Not specified" },
    { label: "Dimensions", render: (p) => p.dimensions || "Not specified" },
    { label: "Seating", render: (p) => (p.seating_capacity ? `${p.seating_capacity}-Seater` : "N/A") },
    { label: "Availability", render: (p) => p.availability || "Not specified" },
  ];

  return (
    <div className="comparison-wrap">
      <h5>Side-by-Side Comparison</h5>
      <table className="comparison-table">
        <thead>
          <tr>
            <th>Feature</th>
            {products.map((p) => (
              <th key={p.product_id}>{p.product_name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}>
              <td className="cmp-label">{row.label}</td>
              {products.map((p) => (
                <td key={p.product_id}>{row.render(p)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
