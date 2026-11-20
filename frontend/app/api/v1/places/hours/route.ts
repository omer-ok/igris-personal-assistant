import { isPlaceHoursInput, isPlaceHoursResponse } from "../../../../../lib/places";
import { proxyPlaces } from "../../../../../lib/places-proxy";
export async function POST(request: Request) { return proxyPlaces(request, "/api/v1/places/hours", isPlaceHoursInput, isPlaceHoursResponse); }
