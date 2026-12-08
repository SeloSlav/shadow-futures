import Link from "next/link";

import { BLOG, BLOG_POSTS, formatBlogDate } from "@/lib/blog";
import styles from "./latest-posts.module.css";

export function LatestPosts() {
  const posts = BLOG_POSTS.slice(0, 3);
  if (!posts.length) return null;

  return (
    <aside id="latest-posts" className={styles.section} aria-labelledby="latest-posts-title">
      <header className={styles.header}>
        <h2 id="latest-posts-title">Latest posts</h2>
        <Link href={BLOG.path}>All blog posts <span aria-hidden="true">→</span></Link>
      </header>
      <ul className={styles.posts}>
        {posts.map((post) => (
          <li key={post.path}>
            <time dateTime={post.published}>{formatBlogDate(post.published)}</time>
            <h3><Link href={post.path}>{post.title}</Link></h3>
            <p>{post.standfirst}</p>
          </li>
        ))}
      </ul>
    </aside>
  );
}
