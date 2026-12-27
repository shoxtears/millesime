// The browser talks to the page's own origin only; this passes its requests on to the API.
// The address is read at run time, so one image serves any port mapping.

export const dynamic = "force-dynamic";

const ROUTES = [/^health$/, /^questions$/, /^ask$/, /^static-answer$/, /^articles\/[^/]+(\/(timeline|diff))?$/];

async function forward(request: Request, { params }: { params: Promise<{ path: string[] }> }) {
  const path = (await params).path.map(encodeURIComponent).join("/");
  if (!ROUTES.some((route) => route.test(path))) return new Response(null, { status: 404 });
  // Another web site must not make a visitor's browser ask: a question costs money. The headers
  // that say so do not reach the API, so the page refuses here.
  if (request.headers.get("sec-fetch-site") === "cross-site") {
    return Response.json({ message: "Requests from other web sites are refused." }, { status: 403 });
  }
  const api = process.env.API_URL ?? "http://127.0.0.1:8100";
  const type = request.headers.get("content-type");
  try {
    const upstream = await fetch(`${api}/${path}${new URL(request.url).search}`, {
      method: request.method,
      headers: type ? { "content-type": type } : undefined,
      body: request.method === "POST" ? await request.text() : undefined,
      // A visitor who leaves stops the run.
      signal: request.signal,
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") ?? "application/json",
        "cache-control": "no-store",
      },
    });
  } catch {
    return Response.json({ message: "The API is not reachable." }, { status: 502 });
  }
}

export { forward as GET, forward as POST };
