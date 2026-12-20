import React, { useState } from "react";

function formatINR(price) {
  if (price === null || price === undefined || Number.isNaN(Number(price))) {
    return "Price unavailable";
  }
  return `₹${Math.round(Number(price)).toLocaleString("en-IN")}`;
}

function availabilityClass(status) {
  const s = (status || "").toLowerCase();
  if (s.includes("out of stock") || s.includes("unavailable")) return "badge badge-out";
  if (s.includes("limited")) return "badge badge-low";
  if (s.includes("in stock") || s.includes("available")) return "badge badge-in";
  return "badge badge-unknown";
}

export default function ProductCard({ product }) {
  const [imgFailed, setImgFailed] = useState(false);
  const showImage = Boolean(product.image_url) && !imgFailed;

  return (
    <article className="product-card">
      <div className="product-image-wrap">
        {showImage ? (
          <img
            src={product.image_url}
            alt={product.product_name}
            className="product-image"
            onError={() => setImgFailed(true)}
          />
        ) : (
          <div className="product-image-fallback">
            <span>Image unavailable</span>
          </div>
        )}
      </div>

      <div className="product-body">
        <div className="product-header">
          <h4>{product.product_name}</h4>
          <span className={availabilityClass(product.availability)}>
            {product.availability || "Unknown"}
          </span>
        </div>

        <p className="product-price">{formatINR(product.price)}</p>

        <dl className="product-specs">
          <div>
            <dt>Colour</dt>
            <dd>{product.colour || "Not specified"}</dd>
          </div>
          <div>
            <dt>Material</dt>
            <dd>{product.material || "Not specified"}</dd>
          </div>
          <div>
            <dt>Dimensions</dt>
            <dd>{product.dimensions || "Not specified"}</dd>
          </div>
          {product.seating_capacity ? (
            <div>
              <dt>Seating</dt>
              <dd>{product.seating_capacity}-Seater</dd>
            </div>
          ) : null}
        </dl>
      </div>
    </article>
  );
}
