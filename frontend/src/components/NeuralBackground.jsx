
import { useMemo } from "react";
import { motion } from "framer-motion";

export default function NeuralBackground() {
  const nodes = useMemo(
    () =>
      Array.from({ length: 38 }, (_, i) => ({
        id: i,
        x: Math.random() * 100,
        y: Math.random() * 100,
        size: Math.random() * 2.5 + 1,
        delay: Math.random() * 5,
      })),
    []
  );

  return (
    <div className="neural-background">
      <div className="neural-glow neural-glow-one" />
      <div className="neural-glow neural-glow-two" />

      <svg className="neural-lines" viewBox="0 0 1000 700">
        {nodes.map((node, i) =>
          nodes.slice(i + 1).map((other, j) => {
            const distance = Math.hypot(
              node.x - other.x,
              node.y - other.y
            );

            if (distance > 22) return null;

            return (
              <line
                key={`${i}-${j}`}
                x1={node.x * 10}
                y1={node.y * 7}
                x2={other.x * 10}
                y2={other.y * 7}
                className="neural-line"
              />
            );
          })
        )}
      </svg>

      {nodes.map((node) => (
        <motion.span
          key={node.id}
          className="neural-node"
          style={{
            left: `${node.x}%`,
            top: `${node.y}%`,
            width: node.size,
            height: node.size,
          }}
          animate={{
            opacity: [0.2, 0.8, 0.3],
            scale: [1, 1.8, 1],
          }}
          transition={{
            duration: 4 + node.delay,
            delay: node.delay,
            repeat: Infinity,
            ease: "easeInOut",
          }}
        />
      ))}
    </div>
  );
}
